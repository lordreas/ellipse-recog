# More nadir drone datasets for the drone-image-to-satellite-map task

Agent `datasets`, 2026-11-26. Brief: find more drone datasets with a downward-looking (nadir) camera, preferably over
built-up areas and with many sequences, so that the satellite map registration (docs/sat_pieces.md section 0: one
nadir image, known ground scale, no position or heading prior; found = 10 m and 5 deg) is not tuned to one flight;
prepare the best freely downloadable ones. No method or baseline was run on the new data; `src/ellipse_recog/core/`
is unchanged; no satellite or map tile was downloaded.

Abbreviations: AGL = above ground level; ASL = above sea level; ENU = local east-north-up frame; GNSS = global
navigation satellite system; INS = inertial navigation system; RTK = real-time kinematic positioning; GSD = ground
sampling distance (metres per pixel); n.v. = not verified on the dataset's own page or paper; HF = Hugging Face.

## 0. Summary

- **Prepared, with truth in the AMtown01 conventions: 20 new sequences, 5,302 new queries.** MARS-LVIG: the 19 camera
  runs besides AMtown01 (AMtown02/03, AMvalley01-03, HKairport x 7, HKisland x 7; 5,001 queries; AMtown01 prepared
  too, as a check) from the UAVScenes re-release on HF
  (the MARS-LVIG Google Drive refused every bag: quota). VPAIR: one 106 km nadir flight over Bonn and the Eifel
  (301 queries, 11 segments).
- **Truth checks:** UAVScenes pose = our AMtown01 bag truth to 0.03 deg heading and 1 m on the ground; against the
  satellite tiles on this machine AMtown01/02/03 sit within 0.8-2.7 m (AMtown02/03 have a 2 m RTK-session shift);
  runs of one area agree to 0-1 m with each other (HK: across one year); VPAIR heading from image motion = truth to
  0.01 deg, scale to 1%.
- **Built-up:** only AMtown (village) and VPAIR (Bonn, towns: about a third of the frames) are built-up. HKairport is
  an airfield in forest, HKisland rocks and sea, AMvalley a dry valley with strong relief (height above ground
  40-150 m within a run: not a similarity without orthorectification).
- **Tiles for the lead:** none for AMtown02/03 and AMvalley (inside the 2,460 km2 map); Hong Kong two small areas
  (90-99 tiles each at zoom 19; 625 km2 squares about 126,000 tiles each; one 2,347 km2 map for both 471,226);
  VPAIR flight box 885 km2 = 378,048 zoom-19 tiles (or zoom 18 / the open NRW orthophotos).
- **Not prepared:** UAV-VisLoc (21 real flights in China; images released rotated and cropped, truth doubtful on the
  flight probed, Zenodo slow), AerialVL (no attitude or height in the released frames), OrthoLoC (287 GB, single
  images), AnyVisLoc (multi-view single shots).
- Split proposal (section 6): lock the whole HKairport area plus unseen runs of the other areas; develop on AMtown02,
  AMvalley01, HKisland01 + HKisland_GNSS01. VPAIR can be split by segment (proposal: even segments development, odd
  locked).
- **VPAIR map (section 10, agent `vpairmap`):** the whole VPAIR box plus 1 km (1,018 km2) as zoom-19 tiles from the
  open orthophotos of NRW (DOP10, 2025, licence dl-de/zero-2-0) and Rhineland-Palatinate (DOP20, 2023, dl-de/by-2-0,
  attribution required); 441,216 tiles, no gap, 7.0 GB. Map minus truth on the even segments (ORACLE): (-0.35, -0.26)
  m median, 1.1 m median length, no turn; the dataset's own renders sit 3-4 m off and are turned 1.5 deg (UTM grid
  north).

## 1. Survey (E1)

Checked on 2026-11-26 on each dataset's own page, repository, archive listing or paper. "Probe" = measured here
on files of the dataset (range requests into the archive, or a small part downloaded).

### 1.1 Candidates with a downward camera

| # | Dataset (paper) | Access, licence, size | Sequences, images | Camera direction, image | Height, scale per image | Truth, heading | Place, built-up, date | Satellite / ortho reference shipped |
|---|---|---|---|---|---|---|---|---|
| 1 | **MARS-LVIG** (Li et al., IJRR 2024, DOI 10.1177/02783649241227968), https://mars.hku.hk/dataset.html | Public Google Drive folder (no login; the per-file links on the page give 404, the folder `1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas` holds the bags). **Refused on 2026-11-26: "Quota exceeded" for every bag** (probe 18:25 and later). CC BY-NC-SA 4.0, academic use. Bags 9.1-32.1 GB (table 4.1) | 21 sequences in the paper (18 over 4 areas + 3 "Featureless"), 23 on the page (2 dusk runs added); camera 10 Hz | Hikvision CA-050, global shutter, 2448 x 2048, rigid on the airframe, "downward-looking" (paper); not on the gimbal (the gimbal carries the DJI L1) | 80 m (AMtown, HKairport), 90 m (HKisland), 130 m (AMvalley) above take-off; Livox Avia LiDAR looks down: height above ground per frame | DJI RTK 1 cm + 1 ppm (paper), DJI attitude 100 Hz: full 6-DoF, heading yes | AMtown: Urtsadzor village, Armenia (859 x 464 m); AMvalley: Azizken forest valley, Armenia (932 x 470 m); HKairport: model airfield, Yuen Long, Hong Kong; HKisland: two small islands, Hong Kong. AM: 18-19 July 2022; HK: 29 Nov and 21 Dec 2022, 24-25 Oct 2023 (probe: image times) | No; DJI L1 point-cloud maps (mapping truth) |
| 2 | **UAVScenes** (Wang et al., ICCV 2025, arXiv 2507.22412), https://huggingface.co/datasets/sijieaaa/UAVScenes | HF, no login, not gated. CC BY-NC-SA 4.0 (GitHub page; the HF tag says CC BY-SA 4.0). `interval5_CAM_LIDAR.zip` 28.7 GB; labels 1.6 GB; DJI Terra maps 6.8 GB | Re-release of 20 MARS-LVIG sequences (all but "Featureless"): every 5th frame (2 Hz), 24,126 images (probe: archive listing) | Same raw images as the bags (probe: AMtown01 frame 1725, mean difference 1 grey level, 0.04 px feature shift) | One LiDAR scan per image (text file); RTK fixes (csv) | `T4x4` camera pose per 10 Hz frame (`sampleinfos_interpolated.json`); probe on AMtown01 against our bag truth: heading 0.03 deg (MAD 0.08), nadir point 0.98 m median (section 3.3) | as MARS-LVIG | No |
| 3 | **UAV-VisLoc** (Xu et al., arXiv 2405.11936; v2: Zenodo record 19603534, 2026-05-18), https://github.com/IntelliSensing/UAV-VisLoc | v2 on Zenodo, open, "Academic Research Use Only"; 196.8 GB (mostly satellite chips); **Zenodo gave 0.2-0.5 MB/s and HTTP 429 after a burst of range requests**. v1 (17.7 GB) on Google Drive: "Quota exceeded"; Baidu: needs an account | v2: 30 flights = 21 real (China) + 9 synthetic (crops of OpenAerialMap images, outside China); 14,998 images (Zenodo page); 30-1,071 images per flight (probe) | Real flights 1-17, 21: fixed-wing mapping camera, 400-800 m ASL (11: 1,970-2,575 m); 18-20: multirotor, 166-170 m ASL (paper: two UAV types). **Images are released centre-cropped and rotated** (1876 x 1876 or 1414 x 1414 px; processing script in the archive): probe on flights 10 and 18: no rotation between consecutive images across 180 deg turns, so they are turned to a fixed direction (flight 18: -5.1 deg from the GNSS track, MAD 1.0 deg: likely magnetic north) | Height ASL only; GSD from image motion against GNSS: flight 10 0.096 m (p10-90 0.08-0.12), flight 18 0.020 m | Per image lat, lon, height ASL, Omega, Kappa, Phi1, Phi2 (meanings not documented). Accuracy not stated. Probe flight 10: direction of the GNSS step against the image step scatters by MAD 12.7 deg (position or time errors of metres); flight 18: MAD 1.0 deg | Yangtze river towns, Taizhou, Huzhou, Yunnan, Huailai, Shandan, Wuxi: villages, towns, farmland, river, hills (paper); 2016-06 to 2023-10, summer and autumn | Yes: Google Earth Pro imagery cut into overlapping chips (per flight; plate carrée; corner coordinates in the dataset's script); "subject to Google Earth terms" (README) |
| 4 | **VPAIR** (Schleiss, Rouatbi, Cremers, arXiv 2205.11567), https://github.com/AerVisLoc/vpair | Direct link https://ltc.cvg.cit.tum.de/vpair/vpair.zip (probe: 200 OK, 20.49 GB, range requests). Academic use only, no commercial use | One single pass of 107 km; 2,706 queries (archive listing; paper: 2,788), 2,706 reference renders + depth, 10,000 distractor renders | Light aircraft (about 150 km/h), camera 1600 x 1200 at 25 Hz under the wing facing down, released at 800 x 600 (paper) | 300-400 m above ground (paper); scale from the pose and the depth renders | SBG Ellipse-D dual-antenna GNSS/INS, 6-DoF poses (`poses.csv`), heading yes; accuracy not stated | Bonn to Eifel, Germany: urban, rural, forest, farmland; 2020-10-13 (paper) | Reference renders from Geobasis NRW orthophotos (0.1 m, 2019-2021) and elevation; the orthophotos themselves are open data (Data licence Germany - Zero - 2.0) |
| 5 | **AerialVL** (He et al., RA-L 2024, DOI 10.1109/LRA.2024.3441491), https://github.com/hmf21/AerialVL | HF `hmf21/AerialVL` (CC BY 4.0 tag), no login: `VAL` 57.8 GB as a 27-part zip, `VPR` 76.5 GB; raw rosbags and the elevation model only on Baidu (needs an account) | 11 sequences of 3.7-11 km (about 70 km); 18,361 images for place recognition | FLIR BFS-U3-31S4C-C on a gimbal (GitHub); downward n.v. | "multiple heights" (values n.v.); no height above ground in the released frames (n.v.) | NovAtel OEM718D, about 1.5 m RMS single point (GitHub); frames named by time, longitude, latitude: **no attitude or heading** in the released frames | Map box 120.42-120.48 E, 36.57-36.60 N (Qingdao area, inferred from the coordinates); March 2023 (folder names) | Yes: two north-up GeoTIFFs and tiles from Google Earth |
| 6 | **AnyVisLoc** (arXiv 2503.10692), https://github.com/UAV-AVL/Benchmark | OneDrive or Baidu; non-commercial academic licence, no redistribution; size n.v. | 24 scenes, 20,077 images (GitHub; paper: 18,000 in 25 regions of 15 cities); single shots, not sequences | Seven DJI models; pitch 5-90 deg (multi-view; nadir share n.v.) | 6-500 m (GitHub; paper 30-300 m); intrinsics given | Poses (K, camera-to-world, roll-pitch-yaw); 40% Phantom 4 RTK | China: urban, towns, campuses, parks, farmland, mountains | Yes: aerial orthophoto + DSM (0.07 m) and Google Earth satellite (0.2 m) + 30 m DSM |
| 7 | **OrthoLoC** (NeurIPS 2025 D&B, arXiv 2509.18350), https://deepscenario.github.io/OrthoLoC | TUM webshare link, no form; CC BY-NC-SA 4.0; 287.3 GB | 16,427 single images, 47 locations, 19 regions (Germany, USA) | Nadir and oblique (mean 14.6 deg, 0-86.8 deg); images released at 1024 px | ≤150 m and >150 m (table 1); scale from the pose | SfM + RTK + GCP, about 5 cm (paper); absolute coordinates released n.v. | Urban, suburban, industrial, rural, highway | Yes: DOP and DSM rasters per sample (own reconstructions, 5 cm; German open geodata) |
| 8 | **ALTO** (Cisneros et al., arXiv 2207.12317), https://github.com/MetaSLAM/ALTO | Only the two 2022 competition rounds (Dropbox); full set "coming soon" since 2022; BSD-3 (repository) | 2 helicopter trajectories, 150 km and 260 km | Downward RGB camera | Laser altimeter (paper abstract) | GPS-INS | Ohio and Pennsylvania, USA | Reference imagery over the flight (paper abstract) |
| 9 | **DenseUAV** (Dai et al., arXiv 2201.09201), https://huggingface.co/datasets/Dmmm997/DenseUAV | HF; code Apache-2.0, data licence n.v. | 27k drone and satellite images, 14 university campuses; single shots at 3 heights per place | Nadir (AnyVisLoc table; n.v. on the DenseUAV page) | 80 / 90 / 100 m (file names) | GPS lat, lon, height per image; heading n.v. | Campuses in China (names n.v.) | Yes: satellite crops per place |
| 10 | QD01 / QD02 (arXiv 2602.23872), https://github.com/VictoireWood/AE-VPR | Release n.v. | 814 + 470 test images | Downward, FLIR BFS 2048 x 1536 | 100-650 m; barometer minus elevation model | GNSS (RTK-capable receiver; use n.v.) | Rural farmland, Qingdao | n.v. |
| 11 | CMHUAV (SLUG, Sensors 2026, DOI 10.3390/s26196030) | Release n.v. | 9 urban sub-regions, 3 heights | Downward, DJI Mavic 3T | 3 levels | Network RTK, fixed solutions only | Urban (city n.v.) | 2025 orthorectified satellite imagery |
| 12 | Denver flights of arXiv 2609.28225 (building-footprint localisation) | **Not released** (no link) | 7 flights, 0.39-3.18 km, 20-256 key frames | Nadir, DJI Mini | 97-116 m AGL | Consumer GPS | Denver area, commercial / suburban / residential; one flight with snow | Uses Microsoft building footprints (no imagery) |
| 13 | MUN-FRL (arXiv 2310.08435) | Link n.v. | 10 sequences, DJI M600 and Bell 412 helicopter, over 100 min | Direction n.v. | n.v. | RTK-GNSS | Urban, highway, hillside, waterfront (St. John's n.v.) | No |
| 14 | OpenDroneMap example data, https://github.com/OpenDroneMap/ODMdata | GitHub / Drive / OneDrive per set; licence per set mostly not stated | 43 sets of 16-7,169 images, one mapping flight each | Nadir mapping (most) | EXIF GPS altitude (ASL or relative) | EXIF GPS (RTK in 4 sets: helenenschacht, tuniu_tw_1/2, waterbury, boruszyn); heading from DJI XMP only where present | Mixed (parks, quarries, towns, farms) | No |
| 15 | USGS EarthExplorer UAS collection | Public domain; **needs a free EROS login** | Many mapping flights (USA) | Mostly nadir | per flight | per flight | USA | Orthomosaics per flight |

Oblique or multi-view only (poor fit, not detailed): University-1652, SUES-200, UAVD4L, CrossLoc, UAVid, VisDrone.
Synthetic only (note): TartanAir, Mid-Air, MatrixCity, GTA-UAV / Game4Loc, VDUAV, CT01 / CT02 of arXiv 2602.23872,
UAV-VisLoc flights 22-30. Aerial (not drone) at national scale: LASED (Estonia, about 1 million images; details
n.v.). SatLoc (Remote Sensing 2025): page refused automated access (403); details n.v.

Probe notes:

- **UAV-VisLoc** (flights 7, 10, 18 downloaded, 0.36 GB; tables of all 30 flights read by range requests): the
  real flights are photogrammetry strips with 60-160 m between images (16 m for 18-20). Flights 18-20 are **thermal**
  (false-colour palette), multirotor, 0.02 m per pixel: an image covers only about 38 m. Flight 10 (fixed-wing,
  farmland by a reservoir): gradient correlation of 36 images against the dataset's own satellite chips at the
  given position, north-up, 0.096 m per pixel, found no consistent offset (1 confident of 36): the scene changed (season, water level) or the position or the
  turn is off, or both; not resolved. The truth would have to be rebuilt per flight (scale and turn from image motion, position from a registration) before
  a 10 m / 5 deg test is fair. Not prepared.
- **VPAIR**: `camera_calibration.yaml` (read from the archive): pinhole 800 x 600, f = 750.6 px, radial-tangential
  distortion; at 300-400 m that is 0.40-0.53 m per pixel and a footprint of about 320-430 m x 240-320 m.

## 2. Ranking for our task

Fit = nadir, scale known per image, truth within a few metres and degrees, built-up, many sequences. Cost = what it
takes to bring the data into the frame-table form of AMtown01.

| Rank | Data | Fit | Cost to prepare | Satellite tiles the lead must get |
|---|---|---|---|---|
| 1 | MARS-LVIG via UAVScenes, area AM: AMtown02, AMtown03, AMvalley01-03 | Same camera and rig as AMtown01; scale from the LiDAR; truth = UAVScenes pose (agrees with our AMtown01 truth to 1 m and 0.03 deg); AMtown village, AMvalley mostly not built-up; 5 runs | **Done** (section 3) | **None**: inside the 2,460 km2 map |
| 2 | MARS-LVIG via UAVScenes, Hong Kong: HKairport 01-03 + GNSS01-03 + GNSS_Evening, HKisland 01-03 + GNSS01-03 + GNSS_Evening | Same quality; new country and light (one evening run per area); built-up low to moderate (section 3.4) | **Done** (section 3) | New: two areas (section 5) |
| 3 | VPAIR | Nadir, GNSS/INS 6-DoF (heading checked to 0.01 deg against the GNSS track), scale from the depth renders (1%), partly urban (Bonn), one 106 km pass (11 segments of 10 km for a split), 0.36-0.49 m per pixel, open orthophoto map possible (Geobasis NRW) | **Done** (section 4) | Flight box 885 km2 (section 4); or the NRW orthophoto (open licence) |
| 4 | UAV-VisLoc v2 real flights | Many flights and regions; nadir mapping camera; but rotated crops, scale and heading to rebuild, positions doubtful on flight 10, three thermal flights | High: about 96 GB from a slow host, truth rebuild | Ships Google Earth chips per flight |
| 5 | AerialVL | 11 sequences, but no attitude, no heading and no height above ground in the released frames | 57.8 GB; truth needs the Baidu rosbags | Ships Google Earth GeoTIFFs |
| 6 | OrthoLoC | Very good truth, Germany and USA, built-up; single images, part oblique, images at 1024 px | 287 GB | Ships DOP / DSM crops; German open orthophotos |
| 7 | AnyVisLoc | Many Chinese scenes with poses; multi-view single shots (nadir subset only) | OneDrive folder, size n.v. | Ships orthophoto and Google Earth maps |
| 8 | ALTO, DenseUAV, ODM sets, others | Partial release (ALTO), no heading (DenseUAV), small single flights with consumer GPS (ODM) | - | - |

## 3. Prepared: MARS-LVIG, all 20 camera sequences, from UAVScenes (E2 items 1 and 2)

### 3.1 Source and conventions

- The MARS-LVIG bags could not be downloaded (Google Drive quota, section 7). UAVScenes re-publishes the same
  frames on HF: `interval5_CAM_LIDAR.zip`, 28,682,115,865 bytes, SHA-256 equal to the host's
  (`c964fca7...9a36d9`), on the drive at `/media/leonard/T9/ellipse-recog/datasets/uavscenes/`. The images stay in
  the archive; the loader reads them by member name (about 0.9 MB per image).
- Images: the raw camera images of the bags (checked on AMtown01 frame 1725: same pixels within JPEG noise, mean
  difference 1 grey level, 3,491 SIFT matches shifted by 0.04 px). So the camera models of the FAST-LIVO2 config hold:
  the AM block (`aerial/camera.py`, as AMtown01) for AMtown and AMvalley, the HK block (fx 1444.43, fy 1444.34, cx
  1177.80, cy 1043.60, k1 -0.0573, k2 0.1210) for the Hong Kong runs (`uavscenes.camera_model`; the levelling
  `uavscenes.nadir_image_k` equals `camera.nadir_image` for the AM model, unit test). The intrinsics in the UAVScenes
  json (f = 1469.5 px, no distortion) are not used.
- Pose truth: UAVScenes `T4x4` (camera to its world frame, one per 10 Hz frame), moved into our local ENU frame by a
  rigid fit of the camera centres to the RTK track of the same run (`rtk_positions_raw.csv`, 5 Hz; cruise frames;
  robust). The RTK is interpolated at the image time plus an offset chosen per run from a scan of -1 to +1 s (the
  offset with the smallest residual; 0.3-1.1 m median residual after the fit). The offset is not one value for all
  runs (-0.65 to +0.60 s): it is the timing or lever arm of the UAVScenes poses, not of the images. The fit rotates the
  UAVScenes frame by at most 0.03 deg.
- ENU frames: area AM uses the AMtown01 frame (`aerial/geo.ORIGIN`, 39.92 N 44.825 E), so AMtown02/03 and AMvalley
  are in the same frame as the existing map. HKairport: origin 22.4164 N 114.0428 E; HKisland: 22.2057 N 114.2597 E
  (site coordinates of the MARS-LVIG paper, section 4), ellipsoid height 0.
- Height above ground: median LiDAR range near the axis (the AMtown01 rule of `scripts/aerial/frames.py`; the
  UAVScenes LiDAR text files are in the LiDAR frame). On AMtown01 it equals the bag value: difference median 0.002 m,
  95% within 0.20 m.
- Truth similarity (loader `src/ellipse_recog/aerial/uavscenes.py`, class `SeqFrames`, same interface as
  `aerial/data.Frames`): `p_enu = s R q + t`, R = heading of the camera x axis, t = camera centre (east, north),
  s = height above ground / height used. The query image is levelled with the camera tilt from gravity (heading
  removed). Difference to AMtown01: the UAVScenes rotation already holds the mount tilt (about 1.3 deg), so no
  `shift_q` is needed; there is no `shift_en` either (that one belongs to the footprint map).
- Cruise: camera height within 5 m of the cruise height and speed above 1 m/s. Query list: every 5th cruise frame
  (2.5 s, as AMtown01); for short runs fewer steps so that each run has at least 200 queries
  (`data/datasets/mars_lvig/<seq>/queries.csv`).

### 3.2 Sequences

Dates from the image times (local time: Armenia UTC+4, Hong Kong UTC+8). "Offset to the first run": position of the
same ground point in this run minus in the first run of the area (cross-run check, section 3.3; 0.5 m grid).

| Sequence | Date, local time | Images (2 Hz) | Cruise | Queries (step) | Path km | Duration s | Speed m/s | AGL median (5-95%) m | Tilt median / 95% deg | Fit to RTK median / 95% m (offset s) | Buildings per query (median; none) | Satellite - drone offset E, N m (confident of 40) | Offset to the first run E, N m (pairs) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AMtown01 | 2022-07-18 13:37 | 2589 | 2378 | 476 (5) | 4.77 | 1294 | 4.0 | 77 (52-88) | 5.1 / 7.8 | 0.30 / 0.51 (+0.15) | 9; 42 | -0.7, -0.2 (33) | reference |
| AMtown02 | 2022-07-18 12:28 | 1380 | 1197 | 240 (5) | 4.77 | 689 | 8.0 | 78 (52-88) | 8.4 / 15.0 | 0.30 / 0.54 (+0.10) | 10; 21 | -1.7, -2.1 (36) | +0.5, +2.0 (26) |
| AMtown03 | 2022-07-18 12:10 | 1120 | 830 | 208 (4) | 4.79 | 559 | 12.0 | 79 (53-89) | 13.4 / 22.8 | 0.32 / 0.61 (+0.05) | 10; 20 | -1.6, -2.1 (28) | +0.5, +2.0 (23) |
| AMvalley01 | 2022-07-19 14:57 | 2260 | 2021 | 405 (5) | 4.17 | 1141 | 4.0 | 119 (40-148) | 4.6 / 7.7 | 0.29 / 0.36 (+0.05) | 0; 215 | +1.0, -0.7 (23) | reference |
| AMvalley02 | 2022-07-19 15:35 | 1266 | 1040 | 208 (5) | 4.17 | 641 | 8.0 | 119 (40-150) | 7.7 / 11.9 | 0.28 / 0.36 (+0.20) | 0; 107 | +1.1, -1.1 (20) | +0.0, +0.0 (35) |
| AMvalley03 | 2022-07-19 15:22 | 961 | 725 | 242 (3) | 4.18 | 485 | 12.0 | 121 (40-154) | 13.0 / 19.9 | 0.34 / 0.97 (+0.00) | 0; 123 | +1.0, -1.0 (12) | +0.0, +0.0 (31) |
| HKairport01 | 2022-12-21 15:07 | 1440 | 1259 | 252 (5) | 1.90 | 720 | 3.0 | 82 (68-93) | 7.1 / 10.9 | 0.27 / 0.41 (-0.20) | - | - | reference |
| HKairport02 | 2022-12-21 16:05 | 786 | 633 | 211 (3) | 1.90 | 395 | 6.0 | 82 (68-94) | 10.8 / 16.2 | 0.29 / 0.51 (+0.05) | - | - | +0.0, +0.0 (26) |
| HKairport03 | 2022-12-21 15:23 | 605 | 441 | 221 (2) | 1.91 | 305 | 9.0 | 83 (68-97) | 13.6 / 22.8 | 0.33 / 0.92 (-0.30) | - | - | +0.0, +0.0 (24) |
| HKairport_GNSS01 | 2023-10-25 15:04 | 1356 | 1148 | 230 (5) | 1.89 | 732 | 3.0 | 80 (70-92) | 3.2 / 6.7 | 0.59 / 1.69 (+0.00) | - | - | +0.2, -0.8 (24) |
| HKairport_GNSS02 | 2023-10-25 15:45 | 747 | 577 | 289 (2) | 1.90 | 403 | 6.0 | 81 (70-94) | 6.9 / 9.8 | 0.83 / 1.86 (-0.65) | - | - | +0.0, -1.0 (26) |
| HKairport_GNSS03 | 2023-10-25 15:29 | 630 | 408 | 204 (2) | 1.91 | 337 | 9.0 | 82 (71-97) | 11.8 / 17.8 | 1.12 / 2.38 (-0.10) | - | - | +0.5, -0.5 (19) |
| HKairport_GNSS_Evening | 2023-10-25 17:40 | 1415 | 1218 | 244 (5) | 1.89 | 727 | 3.0 | 81 (69-93) | 5.2 / 7.1 | 0.25 / 0.52 (-0.10) | - | - | +0.0, +0.0 (22) |
| HKisland01 | 2022-11-29 14:31 | 1317 | 1058 | 212 (5) | 1.70 | 691 | 3.0 | 93 (59-97) | 5.1 / 6.0 | 0.39 / 0.60 (-0.05) | - | - | reference |
| HKisland02 | 2022-11-29 14:07 | 775 | 526 | 261 (2) | 1.71 | 410 | 6.0 | 94 (59-97) | 7.9 / 12.5 | 0.50 / 1.15 (-0.40) | - | - | +0.0, +0.0 (32) |
| HKisland03 | 2022-11-29 14:16 | 599 | 367 | 362 (1) | 1.71 | 320 | 8.9 | 95 (60-99) | 11.4 / 19.7 | 0.40 / 0.75 (-0.45) | - | - | +0.0, +0.0 (29) |
| HKisland_GNSS01 | 2023-10-24 15:16 | 1356 | 1054 | 211 (5) | 1.70 | 713 | 3.0 | 93 (60-97) | 6.4 / 8.6 | 0.64 / 1.40 (+0.60) | - | - | +0.0, -0.5 (26) |
| HKisland_GNSS02 | 2023-10-24 15:52 | 760 | 521 | 261 (2) | 1.71 | 406 | 6.0 | 94 (60-98) | 8.9 / 12.5 | 0.66 / 1.36 (-0.45) | - | - | +0.0, -0.5 (26) |
| HKisland_GNSS03 | 2023-10-24 15:36 | 534 | 355 | 355 (1) | 1.72 | 331 | 8.9 | 96 (60-100) | 12.1 / 18.2 | 0.66 / 1.39 (+0.05) | - | - | +0.0, +0.0 (21) |
| HKisland_GNSS_Evening | 2023-10-24 17:43 | 2230 | 1923 | 385 (5) | 3.39 | 1278 | 3.0 | 92 (60-96) | 4.9 / 6.6 | 0.55 / 1.09 (+0.15) | - | - | +0.8, -0.5 (20) |

Totals: 24,126 images with truth; **5,001 new queries** (AM 1,303 without AMtown01; HKairport 1,651; HKisland 2,047).
All runs of one area fly the same waypoints at three speeds (AM: 4 / 8 / 12 m/s; HK: 3 / 6 / 9 m/s). The HK "GNSS"
runs are a second campaign one year later (October 2023 against November / December 2022) with a dusk run each.

### 3.3 Checks of the truth

| Check | Result |
|---|---|
| AMtown01: UAVScenes pose against our bag truth (RTK + 100 Hz attitude + mount phi 179.3 deg + shifts), 12,944 frames (`scripts/aerial/uavscenes_check.py`) | camera heading -0.03 deg median (MAD 0.08 deg, 5-95%: -0.32..+0.44 deg); the pixel of our levelled-image origin lands 0.98 m median (95%: 1.78 m) from our truth; UAVScenes tilt is 1.27 deg larger: the mount tilt that our `shift_q` (1.7 m at 80 m) stands for |
| AMtown01: same per query (476), loader against `aerial/data.Frames` (`scripts/aerial/uavscenes_vs_bag.py`) | heading -0.03 deg median, 95% within 0.45 deg; height above ground equal (0.002 m median); the levelled-image origins differ by 2.7 m because the two truths level differently (with and without the mount tilt), as expected |
| ORACLE: levelled frame against the satellite tiles on this machine (`google_sat` zoom 19) at the true pose, gradient correlation within +-20 m, 40 frames per run (`scripts/aerial/oracle_overlay.py`, figures `data/work/demos/aerial_datasets/oracle/fig/`) | AMtown01 (-0.74, -0.20) m, spread 0.9 m, 33 of 40 confident; with the bag truth the lead's RoMa offset was (-1.34, -0.62) m and the two truths differ by the footprint shift (0.57, 0.15) m: (-0.77, -0.47) expected, (-0.74, -0.20) measured. **AMtown02 (-1.66, -2.12) m and AMtown03 (-1.63, -2.08) m: the same 2 m north shift in both** (earlier runs of the same day). The cause is the RTK: the three AMtown runs share one UAVScenes world frame (one DJI Terra map), and the fits of that frame to the RTK of each run differ by (+0.9, +2.1, +1.4) m east, north, up between AMtown01 and AMtown02/03 (AMtown02 and 03 equal to 3 cm): two set-ups of the mobile RTK base (D-RTK 2, paper section 4.3). AMvalley01-03: (+1.0..+1.1, -0.7..-1.1) m, fewer confident frames (12-23 of 40) |
| Between runs over the same ground, no tiles (`scripts/aerial/cross_run.py`) | AMtown02 and AMtown03 against AMtown01: (+0.5, +2.0) m, the same shift as against the tiles. AMvalley, HKairport and HKisland runs (including the October 2023 runs and the dusk runs) against the first run of the area: 0.0-1.1 m median, 90% within 1.0-3.2 m |
| By eye: overlays on the tiles | AMtown02 / AMtown03: roofs and roads continue across the checkerboard; AMvalley01 frame 1103: **does not fit one similarity**: the ground under the drone is 124 m away, the valley floor at the image edge much further (height above ground 40-150 m within a run) |

Consequences for the evaluation (proposals, not done): (1) the satellite map needs a georeference offset per RTK
session like `demos/aerial/sat/sat_shift.json` (measured with the truth, as for AMtown01): 2.7 m for AMtown02/03
against 0.8 m for AMtown01, inside the 10 m found radius but not negligible for 5 m; (2) AMvalley is a relief stress test: a
similarity front-end needs the LiDAR or an elevation model to make the query an orthophoto first.

### 3.4 Built-up share

Microsoft building footprints in the image footprint at the true pose (`scripts/aerial/seq_stats.py`, AM only): AMtown
runs median 9-10 buildings per query (20-42 queries with none); AMvalley median 0 (about half of the queries with
none, 16 or fewer with 10 or more). By eye (contact sheets `data/work/demos/aerial_datasets/fig/<seq>_sheet.jpg`):
HKairport = runway, apron, car parks, a few club buildings, roads and much forest (structures in about a third of the
frames; green grass in October 2023, brown in December 2022); HKisland = rocky islets, sea and one building complex
(sea covers about half of most frames). **Only AMtown is a village; none of the new areas is urban.**

## 4. Prepared: VPAIR (E2 item 3)

- Archive `vpair.zip` (20,489,436,499 bytes, the size the host announces; no checksum offered) at
  `/media/leonard/T9/ellipse-recog/datasets/vpair/`; images, renders and depth stay in it. Licence file: academic use
  only, commercial use prohibited, cite the dataset.
- Frame table `data/datasets/vpair/frames_vpair.npz` (`scripts/aerial/prep_vpair.py`; loader
  `src/ellipse_recog/aerial/vpair.py`, class `VpairFrames`, same interface; test `tests/test_aerial_vpair.py`):
  2,706 images of one pass, 106.4 km, 38.6 m between images (max 56 m); local ENU origin 50.65 N 7.10 E.
- Pose: `poses.csv` lat, lon, altitude (489 m median; the paper's "300-400 m above ground" fits an altitude above sea
  level) and roll, pitch, yaw in rad (IMU in NED); camera rotation through `T_cam_imu` of `camera_calibration.yaml`
  (pinhole 800 x 600, f = 750.6 px, radial-tangential). Tilt of the optical axis: median 3.7 deg, 95% 16.3 deg (the
  aircraft banks in turns).
- Height above ground: median depth of the central 20% x 20% of the dataset's depth render at the query position
  (surface model with buildings and trees): median 310 m, 5-95% 271-366 m. GSD of the raw image 0.36-0.49 m.
- Query list `data/datasets/vpair/queries.csv`: every 9th image, **301 queries** (one per about 350 m; consecutive
  queries do not overlap much: an image covers about 330 x 250 m); 11 segments of 10 km (17-32 queries each) for a
  split.
- Built-up by eye (`data/work/demos/aerial_datasets/fig/vpair_sheet.jpg`, 16 evenly spaced queries): Bonn city,
  industrial estates and towns in about 6 of 16 frames, the rest farmland and forest; October 2020 (autumn colours).

Checks (`data/work/demos/aerial_datasets/oracle/vpair_check.json`, `vpair_motion.json`):

| Check | Result |
|---|---|
| Heading and scale from image motion, no map: consecutive images levelled with the truth tilt, SIFT similarity, against the GNSS/INS step (`scripts/aerial/vpair_motion.py`, 148 pairs, 123 with tilt below 8 deg) | heading from motion minus truth heading **+0.01 deg median** (MAD 0.71 deg); image step / GNSS step **1.007** (10-90%: 0.997-1.044): conventions right, depth-render height gives the scale to 1% |
| ORACLE: levelled query, turned north-up with the truth, against the dataset's own nadir north-up render (Geobasis NRW orthophoto) at the query position; turn -10..10 deg in 1 deg steps, shift +-40 m at 1 m per pixel (`prep_vpair.py --check 60`) | 36 of 60 confident; best turn -2 deg (22 frames) or -1 deg (13 frames) (a constant turn between the renders and the truth; the renders are probably north-up in the UTM grid of the NRW data, whose grid convergence at 7.1 E, 50.65 N is about 1.5 deg; the motion check above shows no bias of the truth heading against the GNSS track); render minus query position (-2, -3) m median, 3.6 m median length, 90% within 4.5 m |
| By eye (`oracle/fig/vpair_overlay_*.jpg`) | roads, bridges and field edges continue across the checkerboard |

Satellite map for VPAIR (for the lead): the flight box 50.52521-50.75445 N, 6.74166-7.23249 E (25.5 km x 34.7 km,
about 885 km2) is 378,048 zoom-19 tiles (0.19 m per pixel there; zoom 18 at 0.38 m per pixel would match the 0.4-0.5 m
images with about 94,500 tiles). Per 10 km segment, a 100 km2 square is about 43,000 zoom-19 tiles (table in
`tile_boxes.json`). The Geobasis NRW orthophotos (0.1 m, Data licence Germany - Zero - 2.0) cover the whole flight and
allow a stored map without the tile-server terms. **Built from them (and the RP orthophotos for the south-east
corner): section 10.**


## 5. Boxes for the satellite map (for the lead; no tile was downloaded)

`scripts/aerial/tile_boxes.py` (output `data/work/demos/aerial_datasets/tile_boxes.json`): flight box = cruise camera
positions plus 150 m; the 25 / 100 / 625 km2 maps are squares centred on the flight box. Counts are zoom-19 XYZ tiles
(256 px; 0.229 m per pixel in Armenia, 0.276 m in Hong Kong).

| Area (runs) | Flight box lat0, lon0, lat1, lon1 | Flight box in local ENU (m) | Tiles: flight | 25 km2 | 100 km2 | 625 km2 | Already on this machine |
|---|---|---|---|---|---|---|---|
| AMtown (01-03) | 39.91810, 44.82149, 39.92608, 44.83512 | cameras E -150..715, N -61..525 (AM frame) | 340 | 7,482 | 29,412 | 182,756 | all (inside the 2,460 km2 map, x 327003-327857, y 198205-199059) |
| AMvalley (01-03) | 39.94251, 44.88949, 39.94916, 44.90237 | cameras E 5663..6463, N 2653..3091 (AM frame) | 247 | 7,569 | 29,241 | 182,756 | all |
| HKairport (7 runs) | 22.41344, 114.03982, 22.41837, 114.04620 | cameras E -156..199, N -178..69 (HKairport frame) | 90 | 5,184 | 20,306 | 126,025 | none |
| HKisland (7 runs) | 22.20268, 114.25679, 22.20924, 114.26240 | cameras E -150..128, N -182..240 (HKisland frame) | 99 | 5,112 | 20,306 | 125,670 | none |
| Both HK areas in one map (flight boxes + 12.5 km) | 22.09039, 113.91845, 22.53066, 114.38377 | 49.0 km x 47.9 km = 2,347 km2 | - | - | - | - | 471,226 tiles |

Notes: the 625 km2 square around HKairport reaches 22.53 N and holds a large part of Shenzhen (dense city); the
square around HKisland is about half sea. The two HK areas are about 32 km apart, so a 2,347 km2 HK map like the AM one
holds both.

## 6. Split proposal (E3, for the user's decision; nothing was run)

AMtown01 stays as it is (tune and report parts). Proposal A:

| Set | Runs | Queries | Why |
|---|---|---|---|
| Development | AMtown02; AMvalley01; HKisland01 + HKisland_GNSS01 | 240 + 405 + 212 + 211 = 1,068 | one run of each kind of ground (village, valley with relief, coast) and of each RTK set-up / year, so that values are not tuned to the village |
| Locked (final report only) | **the whole HKairport area (7 runs incl. dusk)**; AMtown03; AMvalley02, AMvalley03; HKisland02, 03, GNSS02, GNSS03, GNSS_Evening | 1,651 + 208 + 450 + 1,624 = 3,933 | one complete area never seen; unseen speeds, the strongest tilt (AMtown03: 13 deg median), the second season and the dusk runs of the dev areas |

VPAIR (one flight, a separate map): segments 0, 2, 4, 6, 8, 10 for development (156 queries), 1, 3, 5, 7, 9 locked
(145 queries); both halves hold Bonn (segments 0-2) and open country. Or lock VPAIR as a whole as a second unseen area
(another country, 300 m height, 0.4 m pixels).

Alternative B: develop on HKairport01 and HKairport_GNSS01 instead of the HKisland runs, and lock the whole HKisland
area (it is mostly sea and rock, so it would be a weak final test of a building-based front-end; HKairport has more
structures). In both, no method result is looked at on a locked run before the final run. (The truth checks of this report
opened a few frames of every run: overlays, contact sheets; no method or baseline was run on any of them.)


Storage: external drive `/media/leonard/T9/ellipse-recog/datasets/`: `uavscenes/` 28.7 GB, `vpair/` 20.5 GB,
`uav_visloc/` 0.36 GB (flights 07, 10, 18, the metadata tables of all 30 flights, `gt.json`, the processing
scripts; nothing of it was run), together 49.6 GB of the 300 GB allowed. Internal disk: frame tables, query lists
and the UAVScenes pose / RTK tables under `data/datasets/mars_lvig/<seq>/` and `.../uavscenes_meta/` (0.18 GB),
`data/datasets/vpair/` (0.8 MB), checks and figures under `data/work/demos/aerial_datasets/` (4 MB).

## 7. Needs the user

| What | Why | Link |
|---|---|---|
| MARS-LVIG bags (10 Hz images, raw 100 Hz attitude, raw GNSS) | Google Drive answered "Quota exceeded" for all 18 bags of the folder on 2026-11-26 (18:25; the automatic retries were cancelled once UAVScenes gave the same frames). A browser download with a Google login usually passes ("make a copy" to one's own Drive). Not needed for the prepared tables. | https://drive.google.com/drive/folders/1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas |
| UAV-VisLoc version 1 (17.7 GB, full-size images with all metadata) | Google Drive "Quota exceeded"; the Baidu copy needs an account | https://github.com/IntelliSensing/UAV-VisLoc |
| UAV-VisLoc version 2, real flights (about 96 GB) | Free, but Zenodo gave 0.2-0.5 MB/s and HTTP 429 to range requests; a download overnight or by the user's browser | https://zenodo.org/records/19603534 |
| AerialVL raw rosbags (with attitude) and elevation model | Baidu only (account) | https://github.com/hmf21/AerialVL |
| USGS UAS mapping flights | Free EROS account login | https://earthexplorer.usgs.gov |
| Pix4D example projects | Registration for a trial; terms: training only | https://support.pix4d.com/hc/en-us/articles/360000235126 |
| QD01 / QD02, CMHUAV, Denver flights of arXiv 2609.28225 | No public download found; would need an e-mail to the authors | see table 1.1 |
| Satellite tiles for the Hong Kong areas | Lead only (boxes and counts in section 5) | - |

## 8. Commands

From the worktree root; `M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"`.

```
# downloads (one file at a time, resumable; never past a refusal)
curl -f -L -C - -o /media/leonard/T9/ellipse-recog/datasets/uavscenes/interval5_CAM_LIDAR.zip \
  https://huggingface.co/datasets/sijieaaa/UAVScenes/resolve/main/interval5_CAM_LIDAR.zip
curl -f -L -C - -o /media/leonard/T9/ellipse-recog/datasets/vpair/vpair.zip https://ltc.cvg.cit.tum.de/vpair/vpair.zip
scripts/aerial/fetch_mars_lvig.sh AMtown02 AMtown03       # MARS-LVIG bags (Google Drive; refused on 2026-11-26)
scripts/aerial/fetch_uav_visloc.sh 01 02 ...              # UAV-VisLoc v2 flights (Zenodo; slow)
env -u PYTHONPATH uv run python scripts/aerial/remote_zip.py URL --list   # read an archive listing by range requests

# MARS-LVIG via UAVScenes: pose and RTK tables (range requests, 167 MB), frame tables, checks
env -u PYTHONPATH uv run python scripts/aerial/remote_zip.py \
  https://huggingface.co/datasets/sijieaaa/UAVScenes/resolve/main/interval5_CAM_LIDAR.zip \
  --out data/datasets/mars_lvig/uavscenes_meta --get-list <member list>
$M scripts/aerial/prep_uavscenes.py AMtown01 AMtown02 AMtown03 AMvalley01 AMvalley02 AMvalley03 HKairport01 ...
$M scripts/aerial/uavscenes_check.py          # UAVScenes pose against the AMtown01 bag truth
$M scripts/aerial/uavscenes_vs_bag.py         # loader against aerial/data.Frames on the AMtown01 queries
$M scripts/aerial/oracle_overlay.py AMtown02 --n 40 --figs 3      # ORACLE: against the satellite tiles
$M scripts/aerial/cross_run.py AMtown02 AMtown01 --n 40           # between runs, no tiles
$M scripts/aerial/seq_stats.py AMtown02 ...   # footprint buildings per query (AM)
$M scripts/aerial/contact_sheet.py HKairport01
$M scripts/aerial/tile_boxes.py               # boxes and tile counts

# VPAIR
$M scripts/aerial/prep_vpair.py --check 60
```

Loader use: `from ellipse_recog.aerial.uavscenes import SeqFrames; F = SeqFrames('AMtown02'); qs = F.queries();
img, valid, nad = F.query_image(i, None, 0.25, F.agl[i]); R, t, s = F.true_similarity(i, None, 80.0)` (VPAIR:
`from ellipse_recog.aerial.vpair import VpairFrames`). Tests: `tests/test_aerial_uavscenes.py`, `tests/test_aerial_vpair.py`.

## 9. What was not done

- No method, baseline or engine run on the new data; `src/ellipse_recog/core/` unchanged; no satellite or map tile
  downloaded (the oracle checks read only the tiles already under `data/datasets/mars_lvig/AMtown01/maps/google_sat`).
- The MARS-LVIG bags (10 Hz frames, raw attitude, raw GNSS) were not downloaded (quota); the UAVScenes 2 Hz frames
  replace them for this task. The "Featureless" sequences are not in UAVScenes.
- UAV-VisLoc, AerialVL, OrthoLoC, AnyVisLoc: surveyed, not prepared (reasons in sections 1-2).
- VPAIR: the land-cover labels of the paper are not in the archive (built-up share by eye only); its 10,000
  distractor renders and the reference renders are kept in the archive but not used.
- The building footprints of Hong Kong were not fetched (built-up share there is by eye only).
- No orthorectification of the AMvalley queries (the LiDAR would allow it).


## 10. VPAIR map (agent `vpairmap`, 2026-11-26)

Brief: one continuous map of the whole VPAIR flight box plus 1 km, from the OPEN official orthophotos, that the
pipeline reads without change, so that the drone-image-to-map registration can run on VPAIR without a position prior
(user, 2026-11-26: "Also download the vpair dataset with its accompanying tiles"). No method or baseline was run;
`src/ellipse_recog/core/` is unchanged. The odd segments (1, 3, 5, 7, 9) are locked: the checks read no image, render or
pose of an odd segment (the overview figure draws the whole track only as a line on the map).

Abbreviations: DOP = digital orthophoto (product of the German state survey offices); NRW = North Rhine-Westphalia;
RP = Rhineland-Palatinate; UTM = Universal Transverse Mercator; ETRS89 = European Terrestrial Reference System 1989;
NCC = normalised cross-correlation.

### 10.1 Sources and licences (checked on the official pages on 2026-11-26, before the first download)

| | NRW (most of the box) | RP (south-east corner only) |
|---|---|---|
| Provider | Geobasis NRW (Bezirksregierung Köln) | Landesamt für Vermessung und Geobasisinformation Rheinland-Pfalz (LVermGeo RP) |
| Product | DOP10: 0.1 m, RGB + near infrared, true orthophoto (surface `bDOM`: roofs on their footprints), JPEG 2000, 1 km tiles, ETRS89 / UTM 32N (EPSG:25832) | DOP20 RGB: 0.2 m, JPEG 2000, 2 km tiles, ETRS89 / UTM 32N |
| Access | Open data portal, file list `index.xml`: https://www.opengeodata.nrw.de/produkte/geobasis/lusat/akt/dop/dop_jp2_f10/ ; per-tile metadata `dop_meta.zip` (flight date, flight block, foliage), world files `dop_j2w.zip` | Metalink file lists per district with SHA-256 per file: https://geobasis-rlp.de/data/dop20rgb/current/meta4/dop20rgb_jp2_07131.meta4 (Ahrweiler), `..._07138.meta4` (Neuwied); linked from the viewer of https://geoshop.rlp.de/opendata-dop20.html |
| Licence | "Datenlizenz Deutschland - Zero - Version 2.0" (https://www.govdata.de/dl-de/zero-2-0): "Jede Nutzung ist ohne Einschränkungen oder Bedingungen zulässig" (Geobasis NRW, "Nutzung von Geobasisdaten und -diensten ... unter Open Data-Prinzipien", Stand 3/2020, https://www.bezreg-koeln.nrw.de/system/files/media/document/file/lizenzbedingungen_geobasis_nrw.pdf; catalogue entry https://ckan.open.nrw.de/dataset/56fb584b-10cf-4009-a405-0bef06bb3e00) | "Datenlizenz Deutschland - Namensnennung - Version 2.0" (https://www.govdata.de/dl-de/by-2-0; text and required source note on https://geoshop.rlp.de/dl-de_by-2-0.html): any use, commercial too, with a source note |
| Attribution | not required; we give "Geobasis NRW 2025, Datenlizenz Deutschland - Zero - Version 2.0" | **required, in this form:** "©GeoBasis-DE / LVermGeoRP2026, dl-de/by-2-0, www.lvermgeo.rlp.de [Daten bearbeitet]" (year of retrieval; "Daten bearbeitet" because we resampled). Every figure or published use of the map must carry it |
| Login, limits | none (plain HTTPS) | none (plain HTTPS) |

Both texts and the source note are also in `<tile root>/dop_nrw_rlp/README.txt` and in `aerial/vpair_map.ATTRIBUTION`.

**Which state covers which part:** of the 1,130 UTM cells of 1 km that the map touches, 939 have an NRW tile; the
other 191 (the south-east corner: Grafschaft, Bad Neuenahr-Ahrweiler, Remagen, Sinzig, and Unkel east of the Rhine)
lie in RP and come from 57 RP tiles. No camera position of the flight lies over an RP cell (the flight starts on the
Rhine at the state border, about 4 km north of Remagen); the RP part is map area for the place search. No cell has a no-data pixel (border tiles of both
states are full images), so the rule is simple: NRW where an NRW tile exists, else RP. Per-cell source and date:
`<tile root>/dop_nrw_rlp/sources.csv`.

**Dates** (the method must cope with the difference; reported, not corrected):

| | Date | Season |
|---|---|---|
| VPAIR flight | 2020-10-13 (paper) | autumn, leaves colouring |
| NRW DOP10, flight block 1444/25 (Euskirchen / Blankenheim; west and Eifel, 368 cells) | 2025-03-19, 03-21, 04-03 | early spring; metadata foliage code 1, leaf-off by eye |
| NRW DOP10, flight blocks 1450/25 and 1451/25 (Bonn and the east, 571 cells) | 2025-04-30, 05-01 (30 cells 07-01) | spring; foliage code 3, leaf-on by eye, rapeseed in flower |
| RP DOP20 (191 cells) | 2023 (tile metadata: created 2023-09-07) | summer (harvested fields by eye) |
| The dataset's reference renders | NRW orthophotos of 2019-2021 (paper) | |

NRW date under the camera, per even segment: 0: 2025-04-30 / 05-01; 2: 05-01; 4: 04-30 / 05-01; 6: 03-21;
8: 03-21 / 04-03; 10: 04-30. So 5 years and the season lie between map and flight; the leaf-off cells (segments 6, 8)
differ most in the forests.

### 10.2 Form (M1)

**XYZ Web-Mercator tiles of 256 px at zoom 19, JPEG quality 90, in the `TileCache` layout**:
`/home/leonard/git/ellipse-recog/data/datasets/vpair/maps/dop_nrw_rlp/19/<x>/<y>.jpg`, x 271935-272700, y
176062-176637: 441,216 tiles, 0.189 m per pixel at 50.65 N. Reason: `satellite.TileCache` and `satellite.raster` read
it unchanged, so the map front-end, the overlays and the image check need no new reader. A tiled GeoTIFF in UTM would
save one resampling step but needs a second reader with the same interface and a frame change in every consumer; the
loss of the extra step is small at 0.189 m against the 0.25-0.5 m that the pipeline samples.

Reprojection and resampling (`scripts/aerial/vpair_map_build.py`):

1. Each NRW tile is decoded at 0.1 m (Pillow with OpenJPEG; OpenCV's JPEG 2000 reader returns one grey band for these
   4-band files) and reduced to 0.2 m by a 2 x 2 box average; the RP tiles are 0.2 m already. Pixel grid from the world
   files (pixel edges on the full kilometre). These 0.2 m cell rasters were a temporary step (80 GB on the external
   drive, deleted after the build).
2. For each tile pixel centre: Web Mercator -> latitude, longitude (WGS84; ETRS89 taken as equal: the two differ by
   about 0.8 m in 2020, inside the measured offset below) -> UTM 32 (Krüger series to n^6, `aerial/utm.py`; equal to
   pyproj 3.7.2 within 1e-9 m, unit test) -> bilinear sample of a 0.2 m mosaic of the pixel's 1 km cell plus 100 m of
   its 8 neighbours (no seam at cell borders). The UTM position is computed exactly at the 4 corners of a tile and
   bilinearly inside it (error below 1 mm, unit test).
3. JPEG quality 90 (the only lossy step after the source's own JPEG 2000 compression).

Resampling chain: NRW 0.1 m -> 0.2 m (box 2 x 2) -> 0.189 m (bilinear); RP 0.2 m -> 0.189 m (bilinear). Check of the
chain: a 400 m raster across a cell border read through `satellite.raster` equals a direct resampling of the 0.2 m
cells (mean absolute difference 1.4 grey levels = JPEG noise; phase-correlation shift 0.002 px).

**Local frame:** origin 50.65 N, 7.10 E, ellipsoid height 0 (`vpair_map.ORIGIN`) = the frame of the VPAIR frame table
(`frames_vpair.npz`, `scripts/aerial/prep_vpair.ORIGIN`): map and truth share one frame. **Box** (`vpair_map.BOX`):
flight box (50.52521-50.75445 N, 6.74166-7.23249 E; in this frame E -25,410..9,395 m, N -13,882..11,680 m) plus 1 km,
rounded outwards to 100 m: **E -26,500..10,400 m, N -14,900..12,700 m (36.9 km x 27.6 km = 1,018 km2)**; the tiles
cover the box plus 100 m.

### 10.3 Download and build (M2)

| Item | Value |
|---|---|
| Files downloaded | 939 NRW (1 km, 20-40 MB each) + 57 RP (2 km, 120-150 MB each) used; 1 more RP tile fetched as the format test (not used) |
| Requests | 999 file requests (997 complete, 1 stopped by our own restart, 1 read time-out of the NRW server, fetched again after a restart); 7 list and metadata requests (NRW `index.xml`, `dop_meta.zip`, `dop_j2w.zip`; 2 RP Metalink lists, 1 RP world file, 1 RP metadata file); about 10 page reads for the licence check. No refusal, no login, no HTTP 403 / 429 |
| Rate | one file at a time, 1 s pause, client name `research-client/0.1`; 3-4 MB/s per file in the evening, 25-40 MB/s after 22:40 |
| Time | download 2026-11-26 20:41-22:47 (2 h 06 min); cell rasters behind the download (4 jobs, 2,700 s of passes); tiles 2,353 s of CPU (about 6 min with 4-6 jobs). SHA-256 of every RP file and the size of every NRW file checked |
| Disk, external drive | `/media/leonard/T9/ellipse-recog/datasets/vpair/dop/`: `nrw/` 21 GB, `rlp/` 6.9 GB, `index/`, `meta/`, `plan.json`, `fetch_log.csv` (every file request): 28 GB in all |
| Disk, internal | `/home/leonard/git/ellipse-recog/data/datasets/vpair/maps/`: tiles 6.5 GB of JPEG (441,216 files, 14.7 KB per tile), 7.0 GB on disk with the build markers (`_build/done/`, 1,105 files), the overview and `sources.csv` |
| Gaps | **none**: every tile of the range written, no tile with a missing pixel, no no-data pixel in any source cell |

Overview (10 m per pixel, UTM north up; white = map box, red = the whole flight track, yellow frames = RP cells):
`<tile root>/dop_nrw_rlp/_overview/overview_track.jpg` (`overview_10m.jpg` without lines). The NRW flight blocks and
the RP part differ in colour (season); the seams follow the block borders.

### 10.4 Checks (M3; even segments only, ORACLE)

`scripts/aerial/vpair_map_check.py` on every query of the even segments (156 frames; output
`data/work/demos/aerial_datasets/oracle/vpair_map_check.{csv,json}`, `vpair_map_shift.json`, figures
`oracle/fig/vpair_map_overlay_<i>.jpg` and `vpair_map_render_<i>.jpg` for frames 0, 504, 1071, 1611, 2169, 2700 = one
per even segment). Confident = NCC peak above 0.2 and 1.2 times the second peak (as in section 4).

| Check | Result |
|---|---|
| (a) Levelled query (truth tilt, true height above ground, 0.5 m per pixel) against the map at the true pose; turn -3..3 deg, shift +-30 m, NCC of gradient magnitudes | 75 of 156 confident (season and 5 years of change: farmland and forest often fail, towns pass). **Map minus truth: (-0.35, -0.26) m median, 1.12 m median length, 90% within 1.92 m. Turn 0 deg for 72 of 75** (+-1 deg for 3): the map is north-up and at the right scale |
| (a) per even segment (confident frames) | 0: (-1.12, +0.23) m (21); 2: (-1.09, -1.07) m (16); 4: (-0.28, +0.87) m (5); 6: (+0.58, -0.49) m (22); 8: (+1.02, +0.10) m (8); 10: (+0.96, -0.27) m (3); spread within a segment 0.2-0.7 m |
| Expected part of (a) from the frame (`vpair_map.projection_offset`): the map places latitude, longitude through the tangent plane at height 0, the levelled query puts the ground straight below the camera at its own height in the frame; the local vertical turns by distance / earth radius | 0.0 m near the origin (segments 0, 2) to (+0.97, +0.46) m in segment 8 (24 km south-west). After this term: (-0.57, -0.24) m median, 1.04 m median length; per segment (-1.1, +0.2) and (-1.1, -1.0) m in the east (0, 2), (+0.1..+0.5, -0.2..-0.8) m in the west (6, 8, 10): a remaining east-west difference of about 1.5 m (other flight blocks of the map, or the truth along the flight; not resolved) |
| (b) The dataset's own render (nadir, north-up, NRW orthophotos 2019-2021, flat ground at the central depth) at the query position against a north-up raster of the map; turn -4..4 deg in 0.5 deg steps, 1 m per pixel | 93 of 156 confident. **Render minus map: (-2, -3) m median, 3.2 m median length, 90% within 5 m. The renders are turned by +1.5 deg** (counter-clockwise) in every segment: they are north-up in the UTM grid (grid convergence 1.4-1.7 deg over the box), not true north. This explains the "-2 deg / -1 deg" of section 4 |
| (c) Query against the render (as section 4, no turn) | 100 of 156 confident; render minus truth (-2, -3) m median, 3.6 m median length: the 3.6 m of section 4 is the renders' offset; the new map agrees with the truth to about 1 m |
| By eye (overlays) | roads, field edges, rivers and roofs continue across the checkerboard in all six segments. In Bonn (frame 504) the roofs of tall buildings lean outwards in the query (perspective image: about 3 m per 10 m of building height at 100 m from the nadir and 310 m height), while the true orthophoto shows roofs on their footprints |

**Offset for the evaluation** (`vpair_map_shift.json`, meaning as `sat_shift.json`: map minus truth, subtracted from
the map points): **(-0.35, -0.26) m**, one value for the whole flight. The per-segment values differ by up to 2.2 m, all
far inside the 10 m found radius; the odd (locked) segments cannot be measured, so the single value is the one to use
there. Optional, truth side: add `vpair_map.projection_offset` per frame and use the residual (-0.57, -0.24) m.

### 10.5 For the next step (M4)

- **Read the map:** `from ellipse_recog.aerial import vpair_map as VM; img, valid = VM.raster(e0, n0, e1, n1, gsd)`
  (= `satellite.raster(VM.cache(), ..., origin=VM.ORIGIN)`); tile root
  `/home/leonard/git/ellipse-recog/data/datasets/vpair/maps`, source `dop_nrw_rlp`, zoom 19, `.jpg`.
- **Frame:** origin `VM.ORIGIN` = (50.65 N, 7.10 E, 0 m), the frame of `VpairFrames` (`F.origin`, `F.enu`,
  `F.true_similarity`). Box `VM.BOX` = E -26,500..10,400 m, N -14,900..12,700 m (1,018 km2); it is not centred on the
  origin, so the front-end must cover the box, not +-h km around a centre.
- **What the AMtown tools need for VPAIR** (not done here): `scripts/aerial/bigmap_frontend.py` has the AM tile root
  and source, the AM chunk-grid origin and centre, `chunk_list` around a centre, and calls `geo.enu_to_geodetic` and
  `satellite.raster` with the default (AM) origin; `satmap.SHIFT` and `pieces` read the AM shift file
  `demos/aerial/sat/sat_shift.json`. For VPAIR: `VM.TILE_ROOT`, `VM.SOURCE`, `origin=VM.ORIGIN` in both calls, a
  chunk grid from the lower corner of `VM.BOX`, and `oracle/vpair_map_shift.json`. One line changed in
  `satellite.raster`: the anti-alias blur now uses the tile resolution at the latitude of the given origin (0.189 m
  here instead of the AM 0.229 m); AM results do not change (the AM calls use the AM origin).
- **Pieces:** 5 km pieces from the lower corner of the box (`pieces.PieceGrid`): 8 x 6 = **48 pieces** (the last
  column 1.9 km wide, the last row 2.6 km), 200 m overlap as at 2,460 km2.
- **Expected cost of the corner map** (scaled by the area from docs/sat_pieces.md section 8, docs/aerial_satellite.md
  section 17 and docs/sat_features.md; the detectors keep a fixed density per km2, so the counts scale with the area;
  not measured on VPAIR, and the landscape and season differ from Armenia):

| Item | Per km2 (AM, measured) | VPAIR box (1,018 km2, expected) |
|---|---|---|
| Front-end, frozen corners `harris05_d5k` | 730-822 km2/h on one core | 1.2-1.4 core-hours (about 15 min with 6 jobs) |
| Front-end, corners with direction `harris05_d5k_ow4` | about 400 km2/h per core | about 2.5 core-hours (25 min with 6 jobs) |
| Front-end, dense count set (`d_harris05_d12k_ow4_z19`) | 290 km2/h per core | about 3.5 core-hours (35 min with 6 jobs) |
| Corner chunk files on disk | 0.53 MB (frozen), 0.7 MB (with direction) | 0.54 GB, 0.7 GB |
| Landmarks | 4,810 | 4.9 million |
| Map triples before the stop lists, 200 m overlap | 89,400 | 91 million |
| Piece files on disk (32 bytes per triple) | 2.9 MB | 2.9 GB |
| Map on the GPU if all pieces stay resident (18 bytes per triple after the stop lists) | 1.3 MB | 1.3 GB |
| Piece build | 2.2 s per piece of 25 km2, one core | about 90 s; host peak about 1 GB |
| Piece load (stop list, layout, chance table) | 8-9 s per piece | about 7 min for 48 pieces in turn |
| Engine time per query, single image / strip of 7 (2,460 km2 run, under load) | 2.3 / 4.6 ms | about 2.3 / 4.7 s |
| Dense corner map of the second check (host) | 0.37 MB | about 0.4 GB |

### 10.6 Commands

From the worktree root; `M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"`.

```
env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py --index   # NRW file list + RP Metalink lists
env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py --plan    # files needed (plan.json), no download
env -u PYTHONPATH uv run python scripts/aerial/vpair_map_fetch.py           # one file at a time, resumable
#   (the NRW dop_meta.zip and dop_j2w.zip were fetched once with curl into <RAW>/meta/)
$M scripts/aerial/vpair_map_build.py cells --workers 6     # 0.2 m cell rasters (80 GB, temporary; delete after tiles)
$M scripts/aerial/vpair_map_build.py tiles --workers 6     # zoom-19 tiles; resumable (maps/_build/done/)
$M scripts/aerial/vpair_map_build.py overview              # overview, sources.csv, README.txt (needs the cells)
scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/vpair_map_check.py --figs 6   # even only
bash scripts/aerial/datasets_checks.sh vpairmap
```

Test: `tests/test_aerial_vpair_map.py` (UTM against pyproj values, tile mapping, box, projection term, the map read
through `satellite.raster`).

### 10.7 What was not done

- No method, baseline, front-end or piece build on the map; `src/ellipse_recog/core/` unchanged.
- The odd segments were not looked at; their offset is not measured (use the single value of 10.4).
- No correction of the season or of the dates (map 2023 / 2025, flight 2020); the historical NRW orthophotos (a 2020
  flight would be closer to the VPAIR date) were not searched.
- The remaining east-west difference of about 1.5 m between segments (10.4) is not explained.
- ETRS89 and WGS84 were taken as equal (about 0.8 m; inside the measured offset).
- 25 of the 26 RP tiles that touch the box only over cells with an NRW tile were not downloaded (NRW border tiles
  are full images; the 26th was the format test).
- No Google, Bing, Esri or other commercial tile was used.
