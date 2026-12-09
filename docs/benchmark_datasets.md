# Benchmarks of the LiDAR place recognition baselines

Agent "benchmark-datasets", 2026-12-02, branch `benchmark-datasets` (from `spires-baselines`). Task: find the
benchmarks on which the baselines of [spires_baselines.md](spires_baselines.md) report results in their own
papers, propose the benchmark set for our paper, and download the openly downloadable data sets to the T9 drive.

Abbreviations: PR = place recognition; LC = loop closure inside one sequence; DB = database (map); R@N = recall at
N; AR@N = average recall at N over all query/database pairs; F1max = maximum F1 score; AP = average precision;
SR = success rate of the pose (within 2 m and 5 deg unless stated); RTE / RRE = relative translation / rotation
error; DoF = degrees of freedom; "nv" = not verified on the paper page (value not found or not readable).

All numbers in sections 1-2 come from the papers (arXiv HTML or PDF) and the official READMEs, read on 2026-12-02.
Sources are listed per method. The BTC paper (T-RO 2024) has no arXiv version; it was read on 2026-12-03 from the
IEEE PDF the user supplied (section 1.4).

**Update 2026-12-09 (MulRan Sejong):** the user downloaded Sejong 01-03 (stamps, poses, GPS, IMU; Ouster scans of
01, 02, 03). They were sorted from `/home/leonard/Downloads` (read only) to the T9 `datasets/mulran/Sejong0x/` in the
layout of DCC01 (`Ouster/<stamp ns>.bin`, `global_pose.csv`, `ouster_front_stamp.csv`, ...). The scanner archives
carry no sequence name; the first scan stamp of each against `ouster_front_stamp.csv` gives: `Ouster-003 (3).tar.gz`
= Sejong01, `Ouster-002 (3).tar.gz` = Sejong02, `Ouster-003 (2).tar.gz` = Sejong03 (script
`scripts/baseline_scale/sejong_extract.sh`).

| Sequence | Scans extracted (stamp file) | Scans with a pose (within 50 ms, reader rule) | Route km | Duration | On disk |
|---|---|---|---|---|---|
| Sejong01 | 28,779 (28,779) | 28,400 | 23.2 | 47 min | yes, 29 GB |
| Sejong02 | 27,494 (27,494) | 27,411 | 23.2 | 46 min | yes, 27 GB |
| Sejong03 | not extracted (27,215 in the stamp file) | | | | no: about 30 GB needed, 20 GB free on the T9 (floor 15 GB) |

- **MulRan is complete for the published protocols** (DCC, KAIST, Riverside 01-03; Sejong 01-02, the
  multi-session pair of EgoNN, BEVPlace++ and Scan Context++). Missing on disk: the Ouster scans of Sejong03 (the
  archive is in the downloads; about 30 GB). Radar and SICK files are not used.
- **Calibration:** the base-to-Ouster extrinsic of the MulRan download page (x 1.7042 m, y -0.021 m, z 1.8047 m, roll
  0.0001 deg, pitch 0.0003 deg, yaw 179.6654 deg; `scripts/lidar_benchmarks/data.py`, class `Mulran`) is the same for
  all MulRan sequences; Sejong uses it as the other places.
- **EgoNN note:** the released EgoNN weights were trained on MulRan Sejong (training part: all of Sejong except the
  test region of DB Sejong01 / query Sejong02); its Sejong numbers are not a held-out test.

**Update 2026-12-03** (user decisions and data state): MulRan DCC 01-03, KAIST 01-03 and Riverside 01-03 are on
the T9 under `datasets/mulran/` (Sejong 01, 02 and the calibration not yet). PointNetVLAD Oxford is dropped from
the benchmark. HeLiPR will be downloaded by the user later. Apollo-SouthBay is not available. Oxford Spires:
section 8.

## Summary

- **Home benchmarks of the six methods we ran:** KITTI odometry (Scan Context, Scan Context++, STD, BTC,
  BEVPlace++, KISS-Matcher), MulRan (Scan Context++, EgoNN, KISS-Matcher), NCLT (Scan Context, STD, BTC,
  BEVPlace++), Apollo-SouthBay (EgoNN, BEVPlace++), Complex Urban (Scan Context, STD, BTC), Wild-Places (BTC),
  Oxford Radar RobotCar (Scan Context++). BTC does not use MulRan (the earlier search snippet was wrong).
- **Proposed core set: KITTI odometry, MulRan, NCLT.** KITTI and MulRan alone cover the home benchmark of all six;
  NCLT adds the long-term multi-session case (15 months, one campus) with an open download and is shared by four
  of the methods. **Optional:** HeLiPR (user downloads later), Wild-Places (on disk; also a BTC benchmark),
  Oxford Radar RobotCar, KITTI-360, plus Boreas and MCD (on disk). Dropped: PointNetVLAD Oxford (user decision
  2026-12-03). Not available: Apollo-SouthBay.
- **Downloaded (open hosts):** NCLT (10 sessions, LiDAR + ground truth + IMU), Wild-Places (downsampled submaps of
  all 8 sequences + poses), PointNetVLAD benchmark (Oxford RobotCar + in-house submaps). See section 5.
- **KITTI odometry: delivered by the user on 2026-12-02** (login required; the lead unpacks it). **Apollo-SouthBay:
  no download link found by the user (2026-12-02); not available.**
- **MulRan:** DCC 01-03, KAIST 01-03, Riverside 01-03 delivered by the user on 2026-12-03; Sejong 01, 02 and the
  calibration still missing (EgoNN protocol needs Sejong).
- **User must download (registration or request form):** MulRan Sejong 01, 02 and calibration (core), HeLiPR
  (later), KITTI-360, Oxford Radar RobotCar, Complex Urban. See section 6.
- **Key fact for the proposal:** most benchmarks are single-sequence LC (KITTI, LoGG3D-Net MulRan protocol,
  OverlapTransformer, LCDNet, SOLiD single-session). Only EgoNN, BEVPlace++ (global localisation table),
  RING++, LCDNet, HOTFLoc++ and KISS-Matcher report a 6-DoF (or 3-DoF) pose, all with the 2 m / 5 deg criterion,
  which is our criterion.

## 1. Per method: own evaluation setup

### 1.1 Scan Context (Kim and Kim, IROS 2018)

| Item | Value |
|---|---|
| Data | KITTI 00, 02, 05, 08 (every scan a node); NCLT 2012-05-26, 2012-08-20, 2012-09-28, 2013-04-05 (node every 2 m); Complex Urban 00, 01, 02, 04 (node every 3 m, two VLP-16 joined) |
| Task | LC inside each sequence; the sequence is its own DB |
| Revisit | true loop if distance < 4 m; the 50 previous nodes are excluded |
| Metrics | precision-recall curve (Fig. 5); no F1max number in the text |
| Headline | Table I: KITTI 00 4,541 nodes / 790 loops; KITTI 08 4,071 / 332 (reverse only). Table II (KITTI 00, Matlab, i7-6700): SC-10 descriptor 0.129 s, search 0.081 s |
| Source | https://gisbi-kim.github.io/publications/gkim-2018-iros.pdf |

### 1.2 Scan Context++ (Kim, Choi, Kim, T-RO 2022)

| Item | Value |
|---|---|
| Data, single session | KITTI 00, 08; MulRan KAIST 03, Riverside 02; Oxford Radar RobotCar 2019-01-11-13-24-51 (two HDL-32E joined); NAVER LABS Pangyo (31 km, not public) |
| Data, multi-session | Oxford Radar: query 2019-01-15-13-06-37, DB 2019-01-11-13-24-51. MulRan: query Sejong 02, DB Sejong 01 |
| Task | LC and cross-session retrieval, top-1 only; semi-metric pose (yaw or lateral shift) |
| Revisit | distance < 8 m; time window δt (value nv); nodes every 1-1.5 m |
| Metrics | precision-recall curve, F1max, recall distribution (KL divergence) |
| Headline | mostly curves (Figs. 8-16). Table VI (Oxford 2019-01-11, 20x60): P 0.81, R 0.47 at F1max. Pangyo pose: 1.03 deg yaw, 0.84 m lateral. 7.4 ms per query (i9-9900) |
| Source | https://arxiv.org/pdf/2109.13494 |

### 1.3 STD (Yuan et al., ICRA 2023)

| Item | Value |
|---|---|
| Data | KITTI 00, 02, 05, 08; NCLT "2012-04-05" (no such session; probably 2013-04-05), 2012-05-26, 2012-08-20, 2012-09-28; Complex Urban 00, 01, 02, 04; Livox data (KA Urban East, own park and indoor data) |
| Input | key frame = 10 accumulated scans |
| Task | LC inside one sequence; 6-DoF pose as a by-product |
| Revisit | distance < 20 m; excluded recent frames nv |
| Metrics | precision-recall curve (Fig. 6); Scan Context and M2DP curves copied from the Scan Context paper |
| Headline | curves only; pose test on KITTI 00 loops with ±5 m / ±5 deg start (Fig. 10); time Fig. 8 |
| Source | https://arxiv.org/pdf/2209.12435 |

### 1.4 BTC (Yuan et al., T-RO 2024)

| Item | Value |
|---|---|
| Data (Sec. VII-A, Table I; 25 sequences, 30 evaluations) | KITTI 00, 02, 05, 06, 07, 08 (poses re-estimated with HBA, the authors' hierarchical bundle adjustment); NCLT 2012-05-26, 2012-08-20, 2012-09-28, 2013-04-05 (NCLT1-4, the Scan Context sessions); Complex Urban Campus00, Urban04, Urban09, Urban10, Urban16 (CU1-5); Wild-Places all 8 (K-01 to K-04, V-01 to V-04; submaps sampled every 1 m); Livox: HORIZON1 (Ka_Urban_East of LiLi-OM), HORIZON2-3 (SUSTech campus), AVIA1-4 (hand-held in parks, drone over mountains; own data). No MulRan |
| Input | submap = 10 accumulated scans (NCLT, Complex Urban with both VLP-16 joined, Livox); one scan (KITTI); the given submaps (Wild-Places) |
| Task | (1) single-session LC: every submap queries all earlier submaps except the 100 most recent; (2) multi-session: DB NCLT1, queries NCLT2-4 (3, 4, 11 months); DB K-01, queries K-02-04 (same day, 6, 14 months); same for Venman; poses of all sessions aligned by HBA (not the official poses); (3) 6-DoF relative pose on ground-truth loop pairs of KITTI 00 and 08, start perturbed by ±10 deg / ±5 m (small) and ±90 deg / ±10 m (large) |
| Revisit | **overlap criterion**: true positive if the two submaps (ground-truth poses, 0.5 m voxels) share > 50% of the occupied voxels; ground-truth loops by the same rule. Table VII also gives AP with the 4 m distance criterion. Pose success: TE < 3 m and RE < 5 deg |
| Metrics | precision-recall curves (Fig. 10, all 30 evaluations), AP; pose: recall, success rate over detected pairs, TE, RE; time per stage (i7-11700K) |
| Headline | Table VII (AP, 4 m distance / overlap): KITTI 00 0.977 / 0.983; 02 0.848 / 0.963; 05 0.938 / 0.969; 06 0.957 / 0.988; 07 0.953 / 0.833; 08 0.935 / 0.985; mean 0.926 / 0.968 (LoGG3D-Net 0.808 / 0.787, LCDNet 0.925 / 0.885). Table V (AP): KITTI 00 0.983, Wild-Places K-03 0.874, HORIZON1 0.890, AVIA1 0.867. Table VI (AP, M = 1): KITTI 08 0.98, NCLT2 0.85. Fig. 13 (multi-session AP, bars only, read from the figure, about): NCLT 0.77 / 0.74 / 0.55; Venman 0.95 / 0.94 / 0.83; Karawatha 0.80 / 0.66 / 0.57. Table IV (pose, small = large perturbation): KITTI 00 recall 97.05%, success 99.68%, TE 0.059 m, RE 0.154 deg, 2.83 ms registration; KITTI 08 96.13%, 100%, 0.095 m, 0.233 deg. Table III: ground-truth loops / submaps KITTI 00 1,037 / 4,541, NCLT1 1,280 / 5,284; mean time 22.6 ms descriptor + 10.3 ms detection = 32.9 ms (4 threads) |
| Reproduction note | the overlap criterion and the HBA poses are not the official ground truth; the multi-session AP cannot be reproduced exactly without the HBA poses (not found released, nv) |
| Source | Yuan et al., IEEE T-RO 40, pp. 1580-1599, 2024, DOI 10.1109/TRO.2024.3353076 (PDF supplied by the user); https://github.com/hku-mars/btc_descriptor |

### 1.5 BEVPlace++ (Luo et al., T-RO 2025) and BEVPlace (ICCV 2023)

| Item | Value |
|---|---|
| Training | KITTI 00 only (about 3,000 frames), weak place labels; the public weights are KITTI (nv in the README) |
| PR, KITTI | 00, 02, 05, 06, 08. BEVPlace split (DB / query frames): 00 0-3000 / 3200-4650; 02 0-3400 / 3600-4661; 05 0-1000 / 1200-2751; 06 0-600 / 800-1100 (BEVPlace++ says "follows prior work") |
| PR, NCLT | DB 2012-01-15; queries 2012-02-04, 2012-03-17, 2012-06-15, 2012-09-28, 2012-11-16, 2013-02-23 |
| PR, MCD | DB ntu_day_01; queries ntu_day_02, ntu_day_10, ntu_night_04, ntu_night_08, ntu_night_13 |
| PR, Oxford | PointNetVLAD benchmark (Oxford + in-house), 4,096 points |
| Global localisation | Apollo-SouthBay (all six routes), MulRan Sejong, NCLT, MCD (DB / query roles nv) |
| LC | KITTI 00, 02, 05, 06, 08 and NCLT; nearest 100 frames excluded; SemanticKITTI poses |
| Revisit | top-1 within 5 m (PR); pose success < 2 m and < 5 deg |
| Metrics | R@1, AR@1, AR@1%, AP, F1max, recall at 100% precision, SR, mean pose errors over successes |
| Headline | Table II KITTI mean R@1 99.7 (08: 99.1). Table IV NCLT R@1 95.3 / 94.2 / 90.2 / 88.9 / 91.3 / 87.8 (query order above); MCD 83.1 / 90.2 / 86.6 / 88.9 / 86.4. Table V Oxford AR@1 96.2, mean 95.4. Table VI LC (AP / F1max / recall at 100% precision): KITTI 00 0.999 / 0.995 / 98.4; 02 0.977 / 0.934 / 70.0; 05 0.994 / 0.982 / 96.2; 06 0.999 / 0.999 / 100; 08 0.999 / 0.984 / 76.4. Table VII global localisation (recall / SR / e_t / e_r): Apollo 88.5 / 81.6 / 0.55 m / 0.29 deg; MulRan 83.1 / 80.7 / 0.49 m / 0.40 deg; NCLT SR 88.5-95.6; MCD SR 77.9-88.8. Table VIII: 20.8 ms features, 0.24 ms retrieval, 12.7 ms pose |
| BEVPlace (ICCV 2023) | KITTI split above, ALITA, Oxford benchmark; KITTI R@1 99.7 / 98.1 / 99.3 / 100.0 (00 / 02 / 05 / 06) |
| Source | https://arxiv.org/html/2408.01841v3, https://ar5iv.labs.arxiv.org/html/2302.14325, https://github.com/zjuluolun/BEVPlace2 |

### 1.6 EgoNN (Komorowski et al., RA-L 2022)

| Item | Value |
|---|---|
| Training | MulRan Sejong training part (35.9k scans) and Apollo-SouthBay without Sunnyvale (72.7k scans) |
| Test, MulRan | Sejong test part: DB Sejong01 (3.8k), query Sejong02 (3.5k) |
| Test, Apollo-SouthBay | SunnyvaleBigLoop: DB MapData (49.0k), query TestData (17k) |
| Test, KITTI | 00: DB first 170 s (1.6k), queries the rest (0.6k) |
| Scan selection | scans skipped below 0.2 m (MulRan) / 1.0 m (SouthBay) displacement |
| Task | cross-session retrieval, then 6-DoF pose from top-1 (128 key points, RANSAC); pose only if top-1 within 20 m |
| Revisit | 5 m and 20 m; pose success < 2 m and < 5 deg |
| Metrics | R@1, R@5, SR, RTE, RRE |
| Headline | Table III R@1 at 5 m: MulRan 0.983, SouthBay 0.957, KITTI 0.974. Table IV SR / RTE / RRE: MulRan 0.996 / 0.19 m / 0.4 deg; SouthBay 0.970 / 0.15 m / 0.4 deg; KITTI 0.997 / 0.12 m / 0.3 deg. 28 ms descriptor, 5 ms matching + RANSAC (RTX 2080Ti) |
| Note | README: `--icp_refine` of the ground-truth poses is needed to reproduce the paper |
| Source | https://arxiv.org/pdf/2110.12486, https://github.com/jac99/Egonn |

### 1.7 KISS-Matcher (Lim et al., ICRA 2025)

| Item | Value |
|---|---|
| Task | global registration only; no PR experiment |
| Data | KITTI 10 m benchmark of 3DFeat-Net (single scans; submaps of W = 1, 3, 5 scans for STD and MapClosures); loop-closing benchmark of Quatro++ on KITTI and MulRan (1,000 pairs per distance band "A~B m"); map-to-map on Kimera-Multi robot maps (qualitative). Not used: KITTI-360, 3DMatch, ETH |
| Success | < 2 m and < 5 deg; RTE / RRE over successes |
| Headline | Table I (KITTI 10 m): RTE 18.10 cm, RRE 0.94 deg, SR 100.00% (with G-ICP 1.10 cm, 0.02 deg). Baselines SR: STD W = 1/3/5 19.60 / 30.58 / 33.09%; MapClosures 69.38 / 82.08 / 86.64%; FPFH + TEASER++ 99.64%; Predator 99.82%. Figs. 5, 7, 8 plots only. About 14 Hz full pipeline (i9-13900) |
| Source | https://arxiv.org/pdf/2409.15615 |

### 1.8 LoGG3D-Net (Vidanapathirana et al., ICRA 2022)

| Item | Value |
|---|---|
| Data | KITTI: test 00, 02, 05, 06, 07, 08, leave-one-out training over the 11 sequences. MulRan: train DCC1, DCC2, Riverside1, Riverside3; test KAIST 1/2/3, DCC3, Riverside2 |
| Task | LC inside one sequence; previous 30 s (KITTI) / 90 s (MulRan) excluded |
| Revisit | < 3 m true positive, > 20 m false positive, 3-20 m ignored (Locus protocol) |
| Metrics | F1max, precision-recall curve; no pose |
| Headline | Table II F1max: KITTI 00 / 02 / 05 / 06 / 07 / 08 0.953 / 0.888 / 0.976 / 0.977 / 1.000 / 0.843 (mean 0.939); MulRan K1 / K2 / K3 / D3 / R2 0.966 / 0.938 / 0.991 / 0.977 / 0.969. 90 ms per query |
| Source | https://arxiv.org/pdf/2109.08336, https://github.com/csiro-robotics/LoGG3D-Net |

### 1.9 MinkLoc3Dv2 (Komorowski, ICPR 2022)

| Item | Value |
|---|---|
| Data | PointNetVLAD benchmark: Oxford RobotCar (2D LiDAR pushbroom accumulated over 20 m) and in-house U.S., R.A., B.D.; ground removed, 4,096 points, coordinates scaled to [-1, 1] (checked on the downloaded files) |
| Protocols | baseline: train Oxford (21.7k), test Oxford (3.0k) and in-house (4.5k). Refined: train Oxford + in-house |
| Task | cross-session retrieval; no pose |
| Revisit | 25 m |
| Metrics | AR@1, AR@1% |
| Headline | Table IV (baseline) AR@1: Oxford 96.3, U.S. 90.9, R.A. 86.5, B.D. 86.3, mean 90.0. Table V (refined): 96.9 / 99.0 / 98.3 / 97.6, mean 97.9 |
| Source | https://arxiv.org/pdf/2203.00972, https://github.com/jac99/MinkLoc3Dv2 |

### 1.10 OverlapTransformer (Ma et al., RA-L 2022)

| Item | Value |
|---|---|
| Data | KITTI: train 03-10, validation 02, test 00. Ford Campus 00 (no training). Haomo (own, not public) cross-session |
| Task | KITTI / Ford LC (earlier scans as DB, nearest 100 excluded); Haomo cross-session retrieval; no pose |
| Revisit | range-image overlap > 0.3 (not a distance) |
| Metrics | AUC, F1max, R@1, R@1% |
| Headline | Table II (AUC / F1max / R@1 / R@1%): KITTI 00 0.907 / 0.877 / 0.906 / 0.964; Ford 0.923 / 0.856 / 0.914 / 0.954. 1.37 ms descriptor, 0.44 ms search |
| Source | https://arxiv.org/pdf/2203.03397 |

### 1.11 RING++ (Xu et al., T-RO 2023)

| Item | Value |
|---|---|
| Data, single session | NCLT 2012-02-04, MulRan DCC01, Oxford Radar 2019-01-11-13-24-51 |
| Data, multi-session (query -> DB) | NCLT 2012-03-17 -> 2012-02-04 (also 2012-08-20 -> 2012-02-04); MulRan Sejong02 -> Sejong01; Oxford Radar 2019-01-15-13-06-37 -> 2019-01-11-13-24-51. Queries every 5 m |
| Task | retrieval + 3-DoF pose, then ICP to 6-DoF (global localisation against a sparse scan map) |
| Revisit | 10 m in the generalisation test; main tests nv |
| Metrics | R@1, F1, AUC; pose SR < 2 m and < 5 deg; TE / RE quantiles |
| Headline | Table II (R@1 / F1 / AUC): NCLT 0.732 / 0.789 / 0.837; MulRan 0.745 / 0.827 / 0.838; Oxford 0.827 / 0.894 / 0.944. Table V with ICP, SR all / of correct retrievals: NCLT 42.37 / 57.88%; MulRan 66.09 / 95.22% |
| Source | https://ar5iv.labs.arxiv.org/html/2210.05984 (arXiv version; T-RO numbers may differ) |

### 1.12 LCDNet (Cattaneo et al., T-RO 2022)

| Item | Value |
|---|---|
| Data | LCDNet: train KITTI 05, 06, 07, 09, test KITTI 00, 08 and KITTI-360. LCDNet†: train KITTI-360 00, 04, 05, 06, test KITTI-360 02, 09 and KITTI. Freiburg (own) for generalisation |
| Task | LC + 6-DoF relative pose |
| Revisit | < 4 m; previous 50 scans excluded; SemanticKITTI poses |
| Metrics | AP (protocol 1: top-1; protocol 2: all pairs), SR (< 2 m, < 5 deg), TE, RE |
| Headline | Table II AP protocol 1 (KITTI 00 / 08 / KITTI-360 02 / 09): LCDNet 0.97 / 0.94 / 0.95 / 0.98; LCDNet† 0.998 / 0.96 / 0.97 / 0.99. Table III KITTI 00 / 08 SR 100% / 100%, TE 0.11 / 0.15 m |
| Source | https://arxiv.org/pdf/2103.05056 |

### 1.13 SOLiD (Kim et al., RA-L 2024)

| Item | Value |
|---|---|
| Data, single session | KITTI 00, 02, 05 with the field of view cut to 60 / 120 / 180 deg |
| Data, multi-session | HeLiPR KAIST04-05, Town01-02, Roundabout01-02 (Aeva and Livox Avia); "Park" multi-robot data (3 VLP-16) |
| Task | LC and cross-session retrieval with yaw; no 6-DoF pose |
| Revisit | 10 m (KITTI); 5 m, scans every 2 m (HeLiPR, Park) |
| Metrics | precision-recall, ROC AUC, F1max, R@1, heading error, Hz |
| Headline | Table II KITTI 00 (AUC / F1max): 60 deg 0.987 / 0.830; 120 deg 0.994 / 0.868; 180 deg 0.994 / 0.868. Table V KAIST04-05 F1max: Aeva 0.886, Avia 0.801 |
| Source | https://arxiv.org/pdf/2408.07330v3 |

### 1.14 Strongest methods 2024-2026

| Method | Data | Task | Revisit / success | Headline |
|---|---|---|---|---|
| HOTFormerLoc (CVPR 2025) | Oxford PointNetVLAD benchmark (25 m); CS-Campus3D (ground query, aerial DB, 100 m); Wild-Places inter-sequence (3 m); CS-Wild-Places (new, 30 m) | retrieval | as listed | Table 4 Oxford mean AR@1 92.1; Table 3 Wild-Places mean AR@1 74.8 (LoGG3D-Net 77.3); Table 2 CS-Campus3D AR@1 80.4 |
| HOTFLoc++ (arXiv 2511.09170, accepted 2026, venue nv) | CS-Wild-Places, Wild-Places, MulRan (train Sejong, DB 01 / query 02 on DCC and Riverside) | retrieval + re-ranking + 6-DoF pose | 5 / 20 m; SR 2 m, 5 deg | mean R@1 90.7 CS-Wild-Places, 91.7 Wild-Places, 97.9 MulRan (20 m); 97.2% of registrations within 2 m / 5 deg; 103 ms |
| TreeLoc++ (arXiv 2603.03695, 2026) | Oxford Forest PR, Evo, Wild-Places V01-04, K01-04 | PR + 6-DoF on tree inventories | 5 m; 0.5 m / 5 deg | Wild-Places intra R@1 V03 0.940, K03 0.864; inter mean R@1 Venman 0.896, Karawatha 0.728 |
| SALSA (arXiv 2407.08260) | EgoNN / SpectralGV split: MulRan DCC, Sejong ("easy"); Apollo, KITTI, ALITA, KITTI-360 ("hard") | retrieval + 6-DoF (RANSAC) | 5 / 20 m; 2 m, 5 deg | Table I easy mean R@1 97.8; Table II hard R@1 86.1 |
| RING# (arXiv 2409.00206) | NCLT (DB 2012-02-04, query 2012-03-17), Oxford Radar | PR from pose estimation, BEV | 10 m; 2 m, 5 deg | Table II R@1 NCLT 0.85, Oxford 0.91 |

Sources: https://arxiv.org/html/2503.08140v2, https://arxiv.org/html/2511.09170, https://arxiv.org/html/2603.03695v1,
https://arxiv.org/html/2407.08260v1, https://arxiv.org/html/2409.00206v2.

## 2. Cross table (method x data set)

LC = loop closure in one sequence; X = cross-session retrieval (map and query sessions); P = pose reported (6-DoF or
3-DoF); T = training data of the public weights; R = registration pairs. Bold = home benchmark of a method we ran.

| Method | KITTI odo. | KITTI-360 | MulRan | NCLT | Apollo-SB | Oxford PNV | Oxford Radar | Complex Urban | HeLiPR | Wild-Places | MCD | Other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scan Context | **LC** 00,02,05,08 | | | **LC** 4 sessions | | | | **LC** 00,01,02,04 | | | | |
| Scan Context++ | **LC** 00,08 | | **LC + X** KAIST03, Riv02, Sejong01/02 | | | | **LC + X** | | | | | Pangyo (private) |
| STD | **LC + P** 00,02,05,08 | | | **LC** 4 sessions | | | | **LC** 00,01,02,04 | | | | Livox own data |
| BTC | **LC + P** 00,02,05,06,07,08 | | | **LC + X** 4 sessions | | | | **LC** 5 seq. | | **LC + X** all 8 | | Livox own data |
| BEVPlace++ | **LC, X, T** 00-08 | | **P** Sejong | **X + P** 7 sessions | **P** 6 routes | X | | | | | X + P | |
| EgoNN | X + P 00 | | **X + P, T** Sejong | | **X + P, T** Sunnyvale | | | | | | | |
| KISS-Matcher | **R** 10 m pairs | | **R** Quatro++ pairs | | | | | | | | | Kimera-Multi maps |
| LoGG3D-Net | LC, T | | LC, T | | | | | | | (Wild-Places paper) | | |
| MinkLoc3Dv2 | | | | | | X, T | | | | (Wild-Places paper) | | |
| OverlapTransformer | LC, T 00 | | | | | | | | | | | Ford, Haomo |
| RING++ | | | LC + X + P | LC + X + P | | | LC + X + P | | | | | |
| LCDNet | LC + P, T | LC + P, T | | | | | | | | | | Freiburg |
| SOLiD | LC 00,02,05 | | | | | | | | X | | | Park |
| HOTFormerLoc | | | | | | X | | | | X | | CS-Campus3D, CS-Wild-Places |
| HOTFLoc++ | | | X + P | | | | | | | X + P | | CS-Wild-Places |
| TreeLoc++ | | | | | | | | | | LC + X + P | | Oxford Forest, Evo |
| SALSA | X + P | X + P | X + P, T | | X + P | | | | | | | ALITA |
| RING# | | | | X + P | | | X + P | | | | | |
| **Count of the 6 we ran** | 6 | 0 | 3 | 4 | 2 | 1 | 1 | 3 | 0 | 1 | 1 | |

## 3. Proposal

### 3.1 How the benchmarks map to our task

Our method needs a map session and a query session with poses in one frame, and answers with a 6-DoF pose and an
accept decision. The benchmarks fall in three groups:

| Group | Data sets | How the field makes a map / query split | Fit to our task |
|---|---|---|---|
| Single-sequence LC | KITTI odometry (00, 02, 05, 06, 08), KITTI-360, Complex Urban | (a) LC: every scan queries all earlier scans except the last N frames / seconds; (b) BEVPlace split: first frame range is the map, a later range of the same sequence is the query (00: 0-3000 / 3200-4650 etc.); (c) EgoNN: first 170 s of 00 is the map | (b) and (c) give a map and a query part in one frame; usable directly. (a) is a different task (no map), but reviewers expect F1max on it; we can report it with our engine run causally (map = all earlier scans) |
| Multi-session, one area | MulRan, NCLT, Apollo-SouthBay, HeLiPR, Oxford Radar RobotCar, Boreas, MCD, Wild-Places | native DB session and query session(s); poses of all sessions in one frame (MulRan, NCLT, HeLiPR, Wild-Places, Boreas) or per route in UTM (Apollo) | direct fit |
| Pre-built submaps | PointNetVLAD Oxford + in-house | fixed 4,096-point submaps, road removed, coordinates scaled to [-1, 1] (no metric scale) | poor fit: no metric scale, no ground, no pose; retrieval only. Report only if a reviewer asks for MinkLoc3Dv2 numbers |

### 3.2 Core set

| Data set | Sequences needed | Protocol (whose) | Sensor | Size (LiDAR + poses) | Licence | Why |
|---|---|---|---|---|---|---|
| **KITTI odometry** | 00, 02, 05, 06, 08 (test); all 00-10 only if a learned baseline is retrained (LoGG3D-Net leave-one-out) | (1) LC: Scan Context (4 m, 50 nodes excluded) and BEVPlace++ (5 m, 100 frames excluded) with SemanticKITTI poses; (2) map / query: BEVPlace split; (3) pose: KISS-Matcher 10 m pairs and EgoNN 00 split | Velodyne HDL-64E, car | 80 GB zip (all 22 sequences; 00-10 cannot be selected), poses 4 MB, calibration 1 MB; SemanticKITTI poses (in the label zip, 179 MB) | CC BY-NC-SA 3.0 | home of 5 of the 6 (SC, SC++, STD, BTC, BEVPlace++, KISS-Matcher); the benchmark every reviewer expects |
| **MulRan** | Sejong 01, 02 (EgoNN, SC++, RING++, BEVPlace++); DCC 01-03, Riverside 01-03 (LoGG3D-Net, HOTFLoc++, KISS-Matcher); KAIST 01-03 (LoGG3D-Net, SC++) | (1) X + P: EgoNN (DB Sejong01, query Sejong02, 5 / 20 m, SR 2 m / 5 deg); same for DCC and Riverside 01 -> 02 (HOTFLoc++); (2) LC: LoGG3D-Net (3 / 20 m, 90 s excluded); (3) pose pairs: Quatro++ | Ouster OS1-64, car | LiDAR zipped: Sejong 01 + 02 24.1 GB; DCC 01-03 11.5 GB; Riverside 01-03 11.0 GB; KAIST 01-03 13.5 GB; all 12: 60.1 GB zipped (124 GB unzipped); poses in each sequence (csv) | nv (not stated on the page; the request form may state terms) | home of EgoNN; used by SC++, KISS-Matcher, RING++, LoGG3D-Net, HOTFLoc++, SALSA; multi-session, so a direct fit. **On disk since 2026-12-03: DCC, KAIST, Riverside 01-03; Sejong 01, 02 missing** |
| **NCLT** | DB 2012-01-15; queries 2012-02-04, 2012-03-17, 2012-06-15, 2012-09-28, 2012-11-16, 2013-02-23 (BEVPlace++); plus 2012-05-26, 2012-08-20, 2013-04-05 (Scan Context, STD; RING++ 2012-08-20) | (1) X + P: BEVPlace++ (5 m, SR 2 m / 5 deg); (2) RING++ 2012-03-17 -> 2012-02-04; (3) LC: Scan Context / STD sessions | Velodyne HDL-32E, Segway (campus, indoor and outdoor) | 10 sessions: 157.6 GB LiDAR archives (106 GB unpacked scans), 1.0 GB ground truth, 1.0 GB sensor data | ODbL / DbCL | home of SC, STD, BEVPlace++ (and RING++); 15 months of seasons and construction; open download; walking-speed robot with indoor parts, closest to the Spires hand-held case |

Coverage: KITTI + MulRan cover the home benchmark of all six methods we ran. NCLT adds the long-term case and the
global localisation table of BEVPlace++ (our closest learned baseline), and it is the only core set with an open
download.

### 3.3 Optional set

| Data set | Sequences | Protocol | Sensor | Size | Licence | Reason |
|---|---|---|---|---|---|---|
| Apollo-SouthBay | SunnyvaleBigLoop (EgoNN); all six routes (BEVPlace++) | EgoNN: DB MapData, query TestData | Velodyne HDL-64E, car | nv | Apollo data terms (nv) | second home of EgoNN; global localisation of BEVPlace++. **No download link found by the user (2026-12-02); not available.** EgoNN and BEVPlace++ stay covered by MulRan (Sejong) |
| HeLiPR | KAIST04-05, Town01-02, Roundabout01-02 (SOLiD); Ouster + Aeva + Avia per sequence | SOLiD multi-session (5 m, scans every 2 m) | Ouster OS2-128, Velodyne VLP-16, Livox Avia, Aeva Aeries II | Ouster: KAIST04 36 GB, KAIST05 34 GB, Town01 70 GB, Town02 78 GB; Avia 3.6-8.9 GB per sequence | nv | inter-LiDAR (different scanners for map and query), the setting of our Spires claim (TLS map vs hand-held) |
| Wild-Places | V-01 to V-04, K-01 to K-04 (all) | Wild-Places paper: inter-sequence (3 m, 12 pairs per site), intra-sequence (V03, V04, K03, K04, 600 s excluded) | Velodyne VLP-16 on a rotating hand-held mount | Clouds_downsampled + poses 19.5 GB (downloaded); full Clouds 300 GB | CC BY-NC-SA 4.0 | forest SOTA benchmark (HOTFormerLoc, HOTFLoc++, TreeLoc++, LoGG3D-Net, MinkLoc3Dv2); hand-held; we already used Venman |
| Oxford Radar RobotCar | 2019-01-11-13-24-51 (DB), 2019-01-15-13-06-37 (query) | SC++ / RING++ | two Velodyne HDL-32E, car | nv (about 10-20 GB LiDAR per traversal, nv) | CC BY-NC-SA 4.0 (nv) | SC++ and RING++ multi-session |
| KITTI-360 | 00, 02, 04, 05, 06, 09 | LCDNet (4 m, 50 scans excluded); SALSA hard set | Velodyne HDL-64E | 119 GB raw scans (all), poses 8.9 MB | CC BY-NC-SA 3.0 | LCDNet home; generalisation |
| PointNetVLAD Oxford | **dropped (user decision 2026-12-03)**; files stay on disk | PointNetVLAD / MinkLoc3Dv2 (25 m, AR@1) | SICK LMS-151 pushbroom (Oxford), Velodyne (in-house) | 5.4 GB zip, 7.1 GB unpacked | nv | retrieval-only, normalised submaps |
| Complex Urban | 00, 01, 02, 04 | Scan Context / STD LC | two VLP-16, car | nv | nv | SC and STD; covered by KITTI and NCLT already |
| Boreas (on disk) | 13 sequences | our own | Velodyne Alpha Prime 128 | 1.1 TB on disk | CC BY 4.0 | our main LiDAR demo; no baseline uses it |
| MCD (partly on disk) | ntu_day_01 (DB), ntu_day_02, ntu_day_10, ntu_night_04, 08, 13 | BEVPlace++ | Ouster OS1-128 and Livox Mid-70 (which one BEVPlace++ uses: nv) | on disk: Mid-70 bags of day_01, 02, 10 (1.0 GB) | CC BY-NC-SA 4.0 (nv) | BEVPlace++ global localisation |

Recommended order for the paper: KITTI (LC + BEVPlace split), MulRan (EgoNN protocol), NCLT (BEVPlace++ protocol)
in the main table; Wild-Places and HeLiPR as the two optional sets that test our claims (hand-held, inter-LiDAR).

## 4. What is on disk (2026-12-02, listing only)

| Location | Data set | Content | Size |
|---|---|---|---|
| T9 `ellipse-recog/boreas/` | Boreas | 13 sequences (2020-11-26 to 2025-08-13) | 1.1 TB |
| T9 `ellipse-recog/datasets/oxford_spires/` | Oxford Spires | TLS map, calibration, 16 sequence folders (folders of the locked sites are present; not opened) | 34 GB |
| T9 `.../wildscenes/` | WildScenes (Venman, Karawatha; from Wild-Places) | WildScenes3d | 21 GB |
| T9 `.../digiforests/` | DigiForests | c1, d2, m1-m5 | 16 GB |
| T9 `.../mcd/` | MCD | ntu_day_01, 02, 10 (Livox Mid-70 bags, poses), calibration | 1.1 GB |
| T9 `.../euroc/`, `hilti_trimble/`, `uavscenes/`, `uav_visloc/`, `vpair/` | camera / visual-inertial / aerial | not LiDAR PR benchmarks | 21-47 GB each |
| repo `data/datasets/forest_other/wild_places_treelocpp/` | Wild-Places Venman, TreeLoc++ tree data | V-01 to V-04, shifted pairs | 0.75 GB |

None of the core benchmarks (KITTI, MulRan, NCLT) was on disk at the start of this task. KITTI odometry was
delivered by the user on 2026-12-02 to `datasets/kitti_odometry/` (layout in its `README.md`; Velodyne scans
unpacked by the lead).

## 5. Downloads of this task

Target: `/media/leonard/T9/ellipse-recog/datasets/<name>/`. Client name "dataset-client/1.0"; no identity sent.
Scripts: `scripts/datasets/nclt_download.sh`, `scripts/datasets/nclt_unpack.sh`, `scripts/datasets/wildplaces_download.py`,
`scripts/datasets/pointnetvlad_download.sh`.

Downloads ran on 2026-12-02 (Wild-Places finished on 2026-12-03). Disk use of this task: about 288 GB (du on
the exFAT drive). Free space after this task and after the KITTI delivery of the user: 358 GB.

| Data set | Folder | Source | Files | Size | Checks | Licence | Citation |
|---|---|---|---|---|---|---|---|
| NCLT | `nclt/` | https://robots.engin.umich.edu/nclt/ ; files from the authors' public bucket https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu/ | 10 sessions: 2012-01-15, 02-04, 03-17, 05-26, 06-15, 08-20, 09-28, 11-16, 2013-02-23, 04-05. Per session: `velodyne_data/<s>_vel.tar.gz`, `ground_truth/groundtruth_<s>.csv`, `covariance/cov_<s>.csv`, `sensor_data/<s>_sen.tar.gz`. Unpacked: `<s>/velodyne_sync/*.bin` (one file per scan) and the sensor data (`ms25.csv` IMU, GPS, odometry, `kvh.csv`). `velodyne_hits.bin` (raw packets, 70% of each archive) not unpacked | archives 157.6 GB LiDAR + 1.0 GB sensor + 1.0 GB ground truth; unpacked scans 106 GB; folder 252 GB | all 40 files match the S3 ETags of the host (MD5, multipart MD5 with 8 MiB parts). Scans per session 16,545-33,612; >= 98.9% of scan times inside the ground-truth time span; 3 scans per session read (8 bytes per point, uint16 x, y, z * 0.005 - 100 m; 22k-169k points, median range 3-20 m) | ODbL 1.0 / DbCL 1.0 | Carlevaris-Bianco, Ushani, Eustice, "University of Michigan North Campus long-term vision and lidar dataset", IJRR 35(9), 2016 |
| Wild-Places | `wild_places/` | https://csiro-robotics.github.io/Wild-Places/ ; CSIRO Data Access Portal collection csiro:56372 v7 (public files, presigned links from the API https://data.csiro.au/dap/ws/v2/collections/72328/data) | 8 sequences V-01 to V-04, K-01 to K-04: `<seq>/Clouds_downsampled/*.bin` (the folder of the official test split script) and `<seq>/submap_poses.csv`; `file_list.json` (listing with sizes). Full-resolution `Clouds` (300 GB) not taken | 63,327 files, 19.50 GB (23 GB on the drive) | every file size equals the portal listing; cloud count = pose rows per sequence (V-01 4,706 ... K-03 15,150); 8 clouds read (float32, 4 values per point, x, y, z within about ±30 m; 8.8k-27k points) | CC BY-NC-SA 4.0 | Knights et al., "Wild-Places: A Large-Scale Dataset for Lidar Place Recognition in Unstructured Natural Environments", ICRA 2023; data DOI 10.25919 (CSIRO collection csiro:56372) |
| PointNetVLAD benchmark (Oxford RobotCar + in-house) | `pointnetvlad_oxford/` | Google Drive link in the README of https://github.com/mikacuy/pointnetvlad (id 1rflmyfZ1v9cGGH0RL4qXRrKhg-8A-U9q; the other link of the README returns 404) | `benchmark_datasets.zip`, unpacked to `benchmark_datasets/` (oxford: 45 runs; inhouse_datasets: university, residential, business runs 1-5; csv locations, `readme.txt`) | zip 5.39 GB; unpacked 7.1 GB, 57,806 files | `unzip -t` no errors; size equals the Content-Length; 14,481 test and 32,267 training submaps; 6 submaps read (float64, 4,096 x 3, coordinates scaled to [-1, 1]) | repository MIT; data terms of Oxford RobotCar (CC BY-NC-SA 4.0, nv for the derived submaps) | Uy and Lee, "PointNetVLAD: Deep Point Cloud Based Retrieval for Large-Scale Place Recognition", CVPR 2018 |
| SemanticKITTI poses (for KITTI) | `kitti_odometry/` (zip moved by the lead to `archives/data_odometry_labels.zip`) | https://www.semantic-kitti.org/assets/data_odometry_labels.zip (open link on https://www.semantic-kitti.org/dataset.html) | only `dataset/sequences/00-21/poses.txt` unpacked (labels not unpacked) | 179.3 MB zip | `unzip -t` no errors; size equals the Content-Length; 00: 4,541 poses, 08: 4,071 (equal to the node counts of Scan Context, Table I) | CC BY-NC-SA 4.0 | Behley et al., "SemanticKITTI", ICCV 2019 |
| KITTI odometry | `kitti_odometry/` | delivered by the user on 2026-12-02 (login site); not downloaded by this task | see the `README.md` there | 80 GB (Velodyne) | by the lead | CC BY-NC-SA 3.0 | Geiger, Lenz, Urtasun, CVPR 2012 |

Notes:
- NCLT: the poses are of the Segway body at about 100 Hz in a local frame common to all sessions (NCLT
  README); scans need the body-to-Velodyne transform of the NCLT development kit (nv: values not copied here).
- PointNetVLAD submaps have no metric scale and no ground; our method cannot run on them without the raw
  Oxford RobotCar data (registration). They serve only to check MinkLoc3Dv2 / HOTFormerLoc reproductions.
- Untrusted downloads: no code from the archives was run; the loaders above are short scripts outside the
  data folders.

## 6. To do for the user (registration or request form)

Do not register from an agent. For each: page, what to tick, size, target folder.

| Data set | Page | What to request / tick | Size | Target folder |
|---|---|---|---|---|
| KITTI odometry (core) | https://www.cvlibs.net/datasets/kitti/eval_odometry.php (login) | **Done: delivered by the user on 2026-12-02** (Velodyne, calibration, poses). SemanticKITTI poses downloaded by this task (section 5) | 80 GB | `datasets/kitti_odometry/` |
| MulRan (core) | https://sites.google.com/view/mulran-pr/download, form https://forms.gle/EmUybUiGc8pR3r7Q6 | **DCC, KAIST, Riverside 01-03 done (2026-12-03).** Still to do: Sejong 01, 02 (Ouster + ground truth; no radar) and the calibration files (direct links on the page) | Sejong 01 + 02: 24.1 GB zipped (59 GB unpacked) | `datasets/mulran/` |
| Apollo-SouthBay (optional) | https://developer.apollo.auto/southbay.html | **No download link found by the user (2026-12-02); not available.** No mirror searched | - | - |
| HeLiPR (optional; the user downloads it later) | https://sites.google.com/view/heliprdataset/download (Google form: name, e-mail, affiliation, sequences) | KAIST04, KAIST05, Town01, Town02, Roundabout01, Roundabout02: Ouster + Avia + Aeva point clouds, LiDAR_GT, calibration | Ouster only: about 380 GB for the six; KAIST04-05 only: 70 GB Ouster + 7 GB Avia + 53 GB Aeva | `datasets/helipr/` |
| KITTI-360 (optional) | https://www.cvlibs.net/datasets/kitti-360/download.php (account) | "Raw Velodyne Scans" (script, select sequences 00, 02, 04, 05, 06, 09), "Vehicle Poses", "Calibrations" | 119 GB for all scans | `datasets/kitti360/` |
| Oxford Radar RobotCar (optional) | https://oxford-robotics-institute.github.io/radar-robotcar-dataset/downloads (registration page linked there) | traversals 2019-01-11-13-24-51 and 2019-01-15-13-06-37: Velodyne left, Velodyne right, INS / ground truth; no radar, no cameras | nv | `datasets/oxford_radar_robotcar/` |
| Complex Urban (optional, low priority) | https://sites.google.com/view/complex-urban-dataset (request form, nv) | urban 00, 01, 02, 04 (renamed in the release; mapping nv): VLP-16 left / right + ground truth | nv | `datasets/complex_urban/` |
| MCD night sessions (optional) | https://mcdviral.github.io/ (open download, nv; not taken: BEVPlace++ LiDAR type nv) | ntu_night_04, 08, 13 | nv | `datasets/mcd/` |

## 7. Notes

- Our 2 m / 5 deg success criterion is the criterion of every pose-reporting paper (EgoNN, BEVPlace++, RING++,
  LCDNet, KISS-Matcher, SALSA, HOTFLoc++). Their "SR" is often computed on retrieval successes only (EgoNN,
  BEVPlace++ errors, KISS-Matcher RTE); report ours on all queries and state both.
- Revisit distances differ (3, 4, 5, 8, 10, 20, 25 m, overlap 0.3). Reproductions must use the paper's own value.
- STD and Scan Context give curves only; a reproduction can be checked only against the figures.

## 8. Oxford Spires: published use and missing sessions (2026-12-03)

### 8.1 What published work reports on Oxford Spires

- **Dataset paper** (Tao et al., IJRR 2025, arXiv 2411.10546): no place recognition, relocalisation or global
  localisation experiment. Its "localisation" benchmark is SLAM / odometry accuracy (Table 3: absolute
  trajectory error, ATE, RMS in m after SE(3) alignment) on the 14 sequences "completely within the ground truth
  TLS map": Keble College 02-05, Observatory Quarter 01-02, Blenheim Palace 01, 02, 05, Christ Church 01, 02, 03,
  05, Bodleian Library 02. Excluded: Keble College 01, Blenheim Palace 03, 04, Christ Church 04, 06 (and
  Bodleian Library 01 and New College 01-04 are not in the table). Headline (VILENS-SLAM / HBA / COLMAP): Christ
  Church 01 0.06 / 0.07 / 0.06 m; Christ Church 03 0.03 / 0.05 / 0.07 m; Blenheim Palace 05 1.05 / 0.14 / 0.26 m;
  Bodleian Library 02 1.11 / 0.89 / 0.27 m. Reconstruction (Table 4): Blenheim Palace 05, Christ Church 02,
  Keble College 04, Observatory Quarter 01. Novel-view synthesis (Table 5): Observatory Quarter, Blenheim Palace,
  Keble College.
- **Place recognition / localisation papers on Oxford Spires: none found** (searches of 2026-12-02 and
  2026-12-03). Checked and negative: ImLPR (CoRL 2025; HeLiPR, MulRan, NCLT), BEV-SLD (arXiv 2603.17159; MCD,
  NCLT, Wild-Places, own factory data).
- **Repository fact**: the Hugging Face repository has a ground-truth trajectory (`gt-tum.txt`) for 13
  sequences only; Christ Church 01 is in Table 3 but has no `gt-tum.txt` (only COLMAP, HBA and VILENS
  trajectories). New College has no TLS map in the repository; `hb-allen-centre` has a TLS map but no sequence.

Note for NCLT: BEV-SLD (2026) uses NCLT map 2012-01-15 with queries 2012-01-22, 02-02, 02-18, 02-19, 03-31,
05-11, 05-26; only 2012-01-15 and 2012-05-26 of these are on disk (not downloaded: not requested).

### 8.2 Downloaded (2026-12-03)

Rule: the sequences of the published benchmark (Table 3) that were not complete on disk, with the same files as
the complete sequence folders of the TLS bench (`raw/lidar-clouds.zip`, `raw/imu.csv`, `processed/trajectory/*`,
`processed/vilens-slam/slam-poses.csv`), and the TLS maps of the sites with none on disk. Source:
https://huggingface.co/datasets/ori-drs/oxford_spires_dataset (anonymous, 2 workers), licence CC BY-NC-SA 4.0.
Script: `scripts/datasets/spires_missing_download.py`. Target: `datasets/oxford_spires/` (same layout).

| Item | Files | Size | Check |
|---|---|---|---|
| Christ Church 01 (development site) | raw clouds, IMU, 3 trajectories (no ground truth in the repository), VILENS poses | 4.70 GB | SHA-256 of the repository (LFS) equal; size equal for small files; `unzip -t` clean, 7,959 files |
| Blenheim Palace 01, 02, 05 (LOCKED) | raw clouds, IMU, 4 trajectories with `gt-tum.txt`, VILENS poses | 2.50 + 2.20 + 1.95 GB | SHA-256 / size equal; not opened |
| Bodleian Library 02 (LOCKED) | as above | 2.90 GB | SHA-256 / size equal; not opened |
| TLS map Blenheim Palace (LOCKED) | `merged-cloud-1cm.pcd`, `FinalizeReport.pdf` | 2.26 GB | SHA-256 equal; not opened |
| TLS map Bodleian Library (LOCKED) | `merged-cloud-1cm.e57` (E57 format, not PCD), `FinalizeReport.pdf` | 3.64 GB | SHA-256 equal; not opened |
| **Total** | 38 files | **20.1 GB** | all OK |

Not downloaded (not in any published table): Keble College 01, Christ Church 04, 06, Blenheim Palace 03, 04,
Bodleian Library 01, New College 01-04; the per-station TLS archives (`individual_cloud_e57.zip`).

### 8.3 Locked sites (file names, sizes and checksums only)

| Site | Sequences in the repository (raw clouds + IMU size) | Ground truth (`gt-tum.txt`) | TLS map | In published work (Table 3 of the dataset paper) | On disk now |
|---|---|---|---|---|---|
| Blenheim Palace | 01 (2.50 GB), 02 (2.20 GB), 03 (5.92 GB), 04 (5.28 GB), 05 (1.95 GB) | 01, 02, 05 | yes: `merged-cloud-1cm.pcd` 2.26 GB (+ per-station e57 8.66 GB) | 01, 02, 05 (ATE); 05 also reconstruction; site in novel-view synthesis | 01, 02, 05 + TLS map |
| Bodleian Library | 01 (9.76 GB), 02 (2.89 GB) | 02 | yes: `merged-cloud-1cm.e57` 3.64 GB (+ per-station e57 16.39 GB) | 02 (ATE) | 02 + TLS map |
| New College | 01 (1.25 GB), 02 (1.65 GB), 03 (3.74 GB), 04 (1.73 GB) | none | **none** in the repository | none | nothing |

New College cannot serve the TLS task (no TLS map, no ground truth). A fair test on a locked site is possible on
Blenheim Palace (3 sequences with ground truth, map 2.26 GB, PCD as the development sites) or on Bodleian
Library (1 sequence with ground truth; map in E57, a reader is needed).

SHA-256 (repository LFS) of the locked files:

| File | SHA-256 |
|---|---|
| ground_truth_map/blenheim-palace/merged-cloud-1cm.pcd | 3bb0c6dbb48822a7d634f6eda9317a84fdf3c4924f8c0f2ca6dc16e84b744830 |
| ground_truth_map/bodleian-library/merged-cloud-1cm.e57 | aa49a92aee68a07be8d4cf7f9f412ed98ad70423fd8fd8e7f8ed1b110d1bfb01 |
| sequences/2024-03-14-blenheim-palace-01/raw/lidar-clouds.zip | e2fd9941427adc69cc52682c6ccabedc58f9a5a3ebb1625bb465527c019c5644 |
| sequences/2024-03-14-blenheim-palace-02/raw/lidar-clouds.zip | f011e9b15c3d2c92bdad8866c4b020e7fa94b106c562209b336be7b0bff87664 |
| sequences/2024-03-14-blenheim-palace-05/raw/lidar-clouds.zip | a15ec1c84c51f01444980996e9f1e3ad20a20f89629d43f20c5cbc6dd9f7f623 |
| sequences/2024-05-20-bodleian-library-02/raw/lidar-clouds.zip | 3760c088c9f81fe07015e0c8501a17b38df6722509d39cdb18e0de6cd6050b65 |

Free space on the T9 after this step: 233 GB.
