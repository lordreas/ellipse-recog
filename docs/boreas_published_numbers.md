# Published numbers for comparison

Collected 2026-11-10 by reading the sources (web). Anything not read in the
source is marked unverified. No paper evaluates STD, BTC, hloc/PnP, NetVLAD,
AnyLoc, MixVPR, BoQ, CosPlace, EigenPlaces, Outram, ROMAN or CLIPPER on
Boreas, and Boreas has no official place-recognition or global-localization
benchmark (its metric-localization benchmark assumes an odometry prior).

## Place recognition on Boreas

| Paper | Database → query | Metric | Numbers | Direction |
|---|---|---|---|---|
| Ma et al., T-IV 2024 ([pdf](https://ira.lib.polyu.edu.hk/bitstream/10397/107735/1/Ma_Evaluation_Range_Sensing-based.pdf)) | 6 sequences incl. 2020-11-26 (reference), 2020-12-01, 2021-01-26 snow, 2021-04-29; LiDAR at 4 Hz, frames >= 1 m apart | top-1 within 4 m; F1max / EP / R@1 (%) | ref 2020-11-26, mean over queries: **Scan Context 98.59 / 95.65 / 97.35**; LiDAR-Iris 99.95 / 99.86 / 99.86; OverlapTransformer 73.31 / 51.61 / 62.10; MinkLoc3Dv2 64.70 / 43.83 / 55.00. Ref = snow: R@1 SC 96.60, Iris 97.83, OT 22.59, Mink 1.11 | not stated |
| Zhao et al., ITDNet ([arXiv 2504.14806](https://arxiv.org/html/2504.14806)) | db 2021-03-30, query 2021-01-26 (snow) | R@1 / F1 within 15 m | easy (forward only) / hard (both directions): OT 0.16 / 0.10 R@1; CVTNet 0.22 / 0.17; ITDNet 0.71 / 0.63 | **explicit: "hard" includes reverse traversals** |
| Nayak et al., RaLF, ICRA 2024 ([arXiv 2309.09875](https://arxiv.org/pdf/2309.09875)) | map 2021-05-13, query 2021-05-06 | R@1 within 3 m | LiDAR-LiDAR: M2DP 0.74, **Scan Context 0.89**, DiSCO 0.93 | not stated |
| Qi et al., LRFusionPR, RA-L 2025 ([arXiv 2504.19186](https://arxiv.org/pdf/2504.19186)) | db 2020-12-18, queries 2021-04-29 rain / 2021-01-26 snow | AR@1 (threshold not found) | MinkLoc3Dv2 94.36 / 19.51; EgoNN 98.81 / 71.13; BEVPlace++ 99.46 / 88.42; MinkLoc++ (LiDAR+camera) 85.67 / 3.51 | not stated |
| Han et al., DXPR ([arXiv 2609.09005](https://arxiv.org/pdf/2609.09005), preprint) | several 2020-21 sequences incl. 2020-12-01, 2021-04-29, 2021-07-20, 2021-09-14 night | R@1/5/10 within 5 m | **DINOv2-SALAD (camera, retrained on Boreas), inter-sequence 71.54 / 79.09 / 81.70** | not stated |

Boreas metric localization (prior-based, for scale only): lidar-to-lidar mean
RMSE lateral / longitudinal / heading 0.032 m / 0.039 m / 0.042 deg (Burnett
et al., RA-L 2022, [arXiv 2203.10174](https://arxiv.org/pdf/2203.10174), map
2020-11-26).

## Closest substitutes

| Source | Setting | Numbers |
|---|---|---|
| BoW3D, RA-L 2022 ([arXiv 2208.07473](https://arxiv.org/pdf/2208.07473)) | KITTI, < 3 m, F1max / EP; 08 = reverse loops only | Scan Context 00 0.750 / 0.609; 05 0.895 / 0.797; **08 0.607 / 0.569** |
| BEVPlace++ ([arXiv 2408.01841](https://arxiv.org/html/2408.01841)) | KITTI 08 (reverse), R@1 within 5 m | LoGG3D-Net 93.5, BEVPlace 92.0, BEVPlace++ 99.1 |
| BEVPlace++, same paper, read by the baseline agent on 2026-11-11 (Tables II, III, VIII, X) | KITTI R@1 within 5 m, 00 / 02 / 05 / 06 / 08; global localisation on KITTI 08; run time on an RTX 3090 | unrotated 100.0 / 99.3 / 100.0 / 100.0 / 99.1; random rotation 99.7 / 97.1 / 98.9 / 100.0 / 97.3; KITTI 08: recall 97.3, success within (2 m, 5 deg) 98.5, mean error 0.54 m / 0.57 deg; features 20.8 ms, retrieval 0.24 ms, pose 12.7 ms. Our port with the released weights: 100.0 / 99.4 / 98.2 / 100.0 / 99.4 unrotated, 99.9 / 97.1 / 98.0 / 100.0 / 98.8 rotated, KITTI 08 success 98.5 |
| Outram / Outram-GSF ([2309.08914](https://arxiv.org/html/2309.08914), [2510.12101](https://arxiv.org/html/2510.12101v1)) | MulRan success (< 5 m, < 10 deg), DCC01 / DCC02 / KAIST01 / KAIST03 | STD 17.57 / 18.06 / 49.61 / 38.96; **BTC 20.08 / 32.25 / 52.97 / 65.17**; Outram 82.53 / 90.48 / 84.41 / 85.64 |
| Outram-GSF Table IV | mean pose error of successes (m / deg) | BTC DCC 1.41 / 1.56, KAIST 0.53 / 0.76; STD DCC 2.09 / 1.52, KAIST 0.68 / 0.55 (before or after refinement not stated) |
| STD paper ([arXiv 2209.12435v2](https://arxiv.org/pdf/2209.12435v2), Fig. 10) | KITTI 00 loops, box plots (read approximately) | STD (SVD) about 0.2 m / 0.5 deg; STD-ICP about 0.03 m / 0.08 deg |
| SALAD, CVPR 2024 ([arXiv 2311.15937](https://arxiv.org/html/2311.15937)) | R@1 within 25 m: MSLS-val / Nordland / Pitts250k / MSLS-challenge | NetVLAD 82.6 / 32.6 / 90.5 / 35.1; MixVPR 88.0 / 58.4 / 94.6 / 64.0; DINOv2-SALAD 92.2 / 76.0 / 95.1 / 75.0 |
| BoQ, CVPR 2024 ([arXiv 2405.07364](https://arxiv.org/html/2405.07364)) | DINOv2-BoQ R@1 | MSLS-val 93.8, MSLS-challenge 79.0, Pitts30k 93.7 |
| MegaLoc, 2025 ([arXiv 2502.17237](https://arxiv.org/html/2502.17237v3), Table 1) | R@1 / R@10 within 25 m | MSLS-val 91.0 / 95.8; Pitts30k 94.1 / 98.2; Pitts250k 96.4 / 99.3; Tokyo 24/7 96.5 / 99.4; SF-XL v1 95.3 / 98.0; SF-XL night 52.8 / 73.8. SALAD in the same table: MSLS-val 88.2, Tokyo 24/7 94.6. The paper names database images that show only one direction (queries facing the other) as a failure case. |
| hloc (Aachen Day-Night, SuperPoint+SuperGlue, NetVLAD top-50) | thresholds usually (0.25 m, 2°) / (0.5 m, 5°) / (5 m, 10°), not verified | day 89.6 / 95.4 / 98.8; night 86.7 / 93.9 / 100.0 |
| ROMAN ([arXiv 2410.08262](https://arxiv.org/html/2410.08262)) | Kimera-Multi outdoor, success <= 1 m and 5 deg | CLIPPER 0.093, ROMAN 0.287, ROMAN-L 0.508; opposite direction (120-180 deg): CLIPPER 0.000, ROMAN 0.189, ROMAN-L 0.432 |

BTC's primary paper (T-RO 2024) could not be opened (closed access, preprint
returned 403); its released code does not evaluate pose accuracy.
