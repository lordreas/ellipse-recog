# More nadir drone datasets for the drone-image-to-satellite-map task

Agent `datasets`, 2026-11-26. Brief: find more drone datasets with a downward-looking (nadir) camera, preferably over
built-up areas and with many sequences, so that the satellite map registration (docs/sat_pieces.md section 0: one
nadir image, known ground scale, no position or heading prior; found = 10 m and 5 deg) is not tuned to one flight;
prepare the best freely downloadable ones. No method or baseline was run on the new data; `src/ellipse_recog/core/`
is unchanged; no satellite or map tile was downloaded.

Abbreviations: AGL = above ground level; ASL = above sea level; ENU = local east-north-up frame; GNSS = global
navigation satellite system; INS = inertial navigation system; RTK = real-time kinematic positioning; GSD = ground
sampling distance (metres per pixel); n.v. = not verified on the dataset's own page or paper; HF = Hugging Face.

## 1. Survey (E1)

Checked on 2026-11-26 on each dataset's own page, repository, archive listing or paper. "Probe" = measured here
on files of the dataset (range requests into the archive, or a small part downloaded).

### 1.1 Candidates with a downward camera

| # | Dataset (paper) | Access, licence, size | Sequences, images | Camera direction, image | Height, scale per image | Truth, heading | Place, built-up, date | Satellite / ortho reference shipped |
|---|---|---|---|---|---|---|---|---|
| 1 | **MARS-LVIG** (Li et al., IJRR 2024, DOI 10.1177/02783649241227968), https://mars.hku.hk/dataset.html | Public Google Drive folder (no login; the per-file links on the page give 404, the folder `1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas` holds the bags). **Refused on 2026-11-26: "Quota exceeded" for every bag** (probe 18:25 and later). CC BY-NC-SA 4.0, academic use. Bags 9.1-32.1 GB (table 4.1) | 21 sequences in 4 areas (+ 3 "Featureless"); camera 10 Hz | Hikvision CA-050, global shutter, 2448 x 2048, rigid on the airframe, "downward-looking" (paper); not on the gimbal (the gimbal carries the DJI L1) | 80 m (AMtown, HKairport), 90 m (HKisland), 130 m (AMvalley) above take-off; Livox Avia LiDAR looks down: height above ground per frame | DJI RTK 1 cm + 1 ppm (paper), DJI attitude 100 Hz: full 6-DoF, heading yes | AMtown: Urtsadzor village, Armenia (859 x 464 m); AMvalley: Azizken forest valley, Armenia (932 x 470 m); HKairport: model airfield, Yuen Long, Hong Kong; HKisland: two small islands, Hong Kong. July 2022 (probe: header times) | No; DJI L1 point-cloud maps (mapping truth) |
| 2 | **UAVScenes** (Wang et al., ICCV 2025, arXiv 2507.22412), https://huggingface.co/datasets/sijieaaa/UAVScenes | HF, no login, not gated. CC BY-NC-SA 4.0 (GitHub page; the HF tag says CC BY-SA 4.0). `interval5_CAM_LIDAR.zip` 28.7 GB; labels 1.6 GB; DJI Terra maps 6.8 GB | Re-release of 20 MARS-LVIG sequences (all but "Featureless"): every 5th frame (2 Hz), 24,126 images (probe: archive listing) | Same raw images as the bags (probe: AMtown01 frame 1725, mean difference 1 grey level, 0.04 px feature shift) | One LiDAR scan per image (text file); RTK fixes (csv) | `T4x4` camera pose per 10 Hz frame (`sampleinfos_interpolated.json`); probe on AMtown01 against our bag truth: heading 0.03 deg (MAD 0.08), nadir point 0.98 m median (section 3.1) | as MARS-LVIG | No |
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
  given position, north-up, 0.096 m per pixel, found no consistent offset (1 confident of 36): the season and the
  water level differ, and the position or the turn of the image is off by more than the 60 m search, or both. The
  truth would have to be rebuilt per flight (scale and turn from image motion, position from a registration) before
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
| 3 | VPAIR | Nadir, GNSS/INS 6-DoF, scale from the pose and the depth renders, partly built-up (Bonn), one 107 km pass (cut into segments for a split), 0.4-0.5 m per pixel, open orthophoto map possible (Geobasis NRW) | 20.5 GB download (started, section 4), loader of a pose table | NRW orthophoto (open licence) or tiles over a 25 x 25 km box |
| 4 | UAV-VisLoc v2 real flights | Many flights and regions; nadir mapping camera; but rotated crops, scale and heading to rebuild, positions doubtful on flight 10, three thermal flights | High: about 96 GB from a slow host, truth rebuild | Ships Google Earth chips per flight |
| 5 | AerialVL | 11 sequences, but no attitude, no heading and no height above ground in the released frames | 57.8 GB; truth needs the Baidu rosbags | Ships Google Earth GeoTIFFs |
| 6 | OrthoLoC | Very good truth, Germany and USA, built-up; single images, part oblique, images at 1024 px | 287 GB | Ships DOP / DSM crops; German open orthophotos |
| 7 | AnyVisLoc | Many Chinese scenes with poses; multi-view single shots (nadir subset only) | OneDrive folder, size n.v. | Ships orthophoto and Google Earth maps |
| 8 | ALTO, DenseUAV, ODM sets, others | Partial release (ALTO), no heading (DenseUAV), small single flights with consumer GPS (ODM) | - | - |

PREPARED_PLACEHOLDER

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
