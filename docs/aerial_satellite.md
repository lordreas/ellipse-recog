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

## 3. Satellite source and terms of use

## 4. Landmarks before hashing

## 5. Place recognition with the shared engine

## 6. Figures

## 7. What the LiDAR could add

## 8. Commands
