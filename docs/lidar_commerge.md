# Commerge: their matching stage on our data, our method on their data (agent "commerge", 2026-11-26)

Status (2026-11-26, 16:05): C1 and C2 done. C3 **not run on MCD NTU**: every MCD file on Google Drive (bags, ground
truth, even the 1 kB calibration file) answered "Quota exceeded" at all six tries from 14:10 to 16:02; a retry loop
runs (section 8). C3 was
run instead on Wild-Places Venman, one of the paper's datasets (qualitative only there, no published numbers). Every
count below can be recounted from the per-query tables in data/work/demos/commerge/tables/ (section 9).

Words: **found** = answer within 2 m and 5 deg of the truth; **near** = other answers within 15 m; **wrong place** =
answers beyond 15 m; **no answer** = refused. **Front part** = SOLiD retrieval (brute force) + KISS-Matcher
registration (+ GICP), per query keyframe. **Full matching stage** = Commerge's steps (A), (B), (C) and the submap
registration, one transform per session pair. **ORACLE** = a number that uses the truth (diagnosis only). Ours = the
frozen reference `ours_gpu_tri_comb_lv2o3` (triples with the object check), never tuned on new data.

## Summary

**C2, Boreas freeway (map drive 57.4 km, 22,003 keyframes; every 2nd scan of both query drives; thresholds chosen on
Glen Shields validation; our numbers are the stored per-scan results of the same scans):**

| Queries | n | Recall@1, their 5 m rule | front part: found / near / wrong / no answer | ours: found / near / wrong / no answer |
|---|---|---|---|---|
| same direction (FA) | 2,840 | 1,501 / 2,840 = 0.529 | 1,614 / 0 / **43** / 1,183 | **2,759** / 0 / 0 / 81 |
| opposite direction, all | 2,895 | 8 / 111 = 0.072 | 42 / 0 / **72** / 2,781 | **1,455** / 2 / 0 / 1,438 |
| opposite, 0-15 m from the map drive | 295 | 8 / 111 | 8 / 0 / 6 / 281 | 283 / 0 / 0 / 12 |
| opposite, 15-30 m | 477 | - | 7 / 0 / 7 / 463 | 379 / 0 / 0 / 98 |
| opposite, 30-50 m | 1,999 | - | 27 / 0 / 58 / 1,914 | 778 / 2 / 0 / 1,219 |
| opposite, over 50 m | 124 | - | 0 / 0 / 1 / 123 | 15 / 0 / 0 / 109 |
| guard: Glen Shields set E against the freeway map | 615 | - | **6 answers** (all false) | 0 answers |

Time per query (median, machine shared with other agents): front part 1.1-1.2 s (SOLiD 14 ms, retrieval 13-16 ms,
KISS-Matcher 0.95-1.10 s on 4 threads, GICP 0.15-0.43 s; 0.55 s on a quieter machine); ours 11.5-15.6 ms engine (GPU) plus the object
extraction (250-260 ms with the CPU extractor of the stored run; 0.7 ms with the GPU extractor, item L9). Map: front
part 9.9 MB of descriptors **plus 12.0 GB of keyframe scans** for the registration (209 MB per km); ours 38.8 MB of
objects (0.68 MB per km), from which the GPU index (357 MB) is built.

**C3, Wild-Places Venman (substitute for MCD; same keyframes for both methods):**

| Pair | keyframes (map keyframe within 5 m) | Recall@1, 5 m rule | front part: found / near / wrong / no answer | ours | one alignment of the two sessions, RMSE of B's keyframes: ours / front part / full matching stage | bytes exchanged: ours (B's objects) / front part / full stage |
|---|---|---|---|---|---|---|
| V-01 -> V-02 (tune) | 1,100 (1,053) | 0.122 | 128 / 13 / 0 / 959 | **475** / 1 / 0 / 624 | 0.26 / 0.23 / 1.81 m (median of 9 repeats; 12.9 m in one run) | 2.8 / 72.5 / 3.9 MB |
| V-02 -> V-03 (report) | 1,204 (671) | 0.082 | 39 / 5 / 1 / 1,159 | **227** / 0 / 0 / 977 | 0.31 / 0.39 m / no merge (wrong region chosen, registration failed 10 of 10) | 3.0 / 22.7 / 4.6 MB |

**Verdict.** Our method finds 1.7 times (same direction) and 35 times (opposite direction) as many freeway scans as
the front part of Commerge, with no wrong place against 43 and 72, and 0 against 6 answers on the guard; on Venman 3.7
and 5.8 times as many keyframes, 0 wrong. The loss of the front part is the SOLiD retrieval, not the registration:
when its top 1 is at the right place, KISS-Matcher gives a found pose in 1,557 of 1,558 freeway scans, and with the
true nearest keyframe it registers 93% of the opposite-direction scans at 15-50 m (461 of 495; ORACLE). SOLiD ranks the true
keyframe of an opposite-direction scan at about 7,000 of 22,003 (median): it carries no place information across the
carriageway. Commerge's own strength is the exchange: 448 bytes per keyframe and, in the full stage, a few scans for
one merge (3.9-4.6 MB with the descriptors here; the paper reports 2.9-3.9 MB in all on NTU). Our method needs no scan at all: B's
objects, 12 bytes each, about 2.5 kB per keyframe, give a pose per keyframe, so one merge from all answers costs 2.8-3.0
MB on Venman and is 0.26-0.31 m accurate. The full matching stage is fragile on this data: on the tune pair its
registration of the same two submaps gave 1.25, 7.49 and 12.98 m in three runs (8 of 9 further repeats 1.26 m); on the
report pair it chose a region whose 32 pairs are all wrong and gave no merge.

## C1. The paper and the code

Paper: H. Kim, J. Choi, J. Kim, G. Yang, S. Jeong, H. Lim, Y. Cho, "Commerge: Communication-Efficient, Robust and
Fast LiDAR Map Merging Framework for Multi-Robot Coordination in Resource-Constrained Scenarios", arXiv 2606.25386v1
(24 June 2026; IJRR 2026 according to the code release). Read in full (49 pages).

**Pipeline (paper, Fig. 1 and sections 4-5).**
1. Each robot runs FAST-LIO2 odometry with a GTSAM pose graph; intra-robot loops from SOLiD (Kim et al., RA-L 2024),
   checked by point-to-point ICP. Keyframes every 1.0 m; every scan voxelised at 1.0 m; one SOLiD descriptor per
   keyframe from the single scan (no accumulation). SOLiD = 448 bytes per keyframe.
2. The robots send descriptors and poses to a server. The server builds the dense affinity matrix of all descriptor
   pairs (L2 distance, eq. 19-20; no k-d tree, "to keep the diagonal patterns").
3. Step (A), sequential matching: threshold the matrix (tau_inter = 0.10 or 0.05), 8-connected components, keep the
   cluster with the lowest mean distance whose bounding box covers at least tau_area = 10,000 cells.
4. Step (B), balanced vertex cover of the bipartite loop graph (MILP, unit weights, each robot at least half of the
   smaller side; Gurobi).
5. Step (C), maximum edge-weighted clique of the loop-compatibility graph (MIQP, Gurobi): two loops are compatible
   if their keyframe distances differ by less than tau_con = 5 m; weight exp(-kappa_1 kappa_12 kappa_2).
6. The robots send only the scans of the loops in the clique. The server builds one submap per robot and registers
   them once: KISS-Matcher (coarse, global) then small-GICP (fine). The result is ONE transform per robot pair.

**Metrics (section 6.2).**
- e_rmse (eq. 53): robot alpha's estimated trajectory is aligned to its truth by Umeyama; that alignment and the
  estimated inter-robot transform are applied to robot beta's estimated trajectory; RMSE against beta's truth (EVO).
- t_comm (eq. 54): time from the first to the last transmission, summed over the robots, on a real WiFi link.
- d_exch (eq. 55): total payload of all messages (descriptors and scans).
- Place recognition (Table 10 only): Recall@1 = TP1 / N_GT, with N_GT the number of ground-truth loop closures and TP1
  the queries whose top-ranked match is a true positive; AUC of precision over recall; F1 max. **The paper does not
  state the distance that makes a match "true".** The code release and the SOLiD release use 5 m ("a pair is
  correct within 5 m in ground truth", Commerge docs/GUIDE.md; "within 5 m", SOLiD slam/config/GUIDE.md). We use 5 m
  as "their rule": Recall@1 = queries whose top 1 lies within 5 m of the true position / queries with a map keyframe
  within 5 m.
- Registration (Table 11 only, Kimera-Multi Tunnel): success = RTE < 2 m and RRE < 5 deg (the limits of our "found");
  success rate = successes / attempts.

**Their published numbers for MCD NTU (Livox Mid-70, 70.4 deg circular field of view, one non-repetitive line, 9,984
points per 0.1 s sweep; not the Ouster).**

| Pair | SOLiD Recall@1 / AUC / F1 max (Table 10) | e_rmse Commerge / KISS-Matcher map-level (Table 3) | d_exch Commerge / KISS-Matcher / baselines (Table 4) | t_comm Commerge (Table 4) |
|---|---|---|---|---|
| NTU 01-02 | 0.587 / 0.587 / 0.608 | 1.783 m / 0.679 m | 2.9 MB / 5.5 MB / 252.4 MB | 3.449 s |
| NTU 01-10 | 0.351 / 0.740 / 0.689 | 2.594 m / 1.817 m | 3.9 MB / 7.5 MB / 332.0 MB | 4.637 s |

Ablation on NTU 01-10 (Table 8): step (A) alone 1.826 m, 24.1 s, 20.3 MB; (A)+(B)+(C) 1.792 m, 4.637 s, 3.9 MB. The
earlier summary in the brief is confirmed (Recall@1 0.351 on NTU 01-10; d_exch 2.9 against 252.4 MB on NTU 01-02).
Wild-Places Venman appears only qualitatively (Fig. 17: V02-V03, V03-V04, V02-V04 merged, point-to-point distances).

**Code release.** Public: github.com/sparolab/Commerge (BSD 3-Clause; commit 545b29c of 2026-11-22; Python and a C++
port). The PyPI package `commerge` 2.1.0 is identical to the repository's python/ folder (file by file). It runs
**without Gurobi**: both problems are also written as MILPs for SciPy's HiGHS ("returns the same selection, only slower
on the largest regions"). So the full matching stage was run here with HiGHS (section 4.3). The release differs from
the paper in its defaults: the affinity is the cosine similarity of R-SOLiD (higher = more similar) instead of the L2
distance; step (C) uses a distance mismatch of at most 3 m (paper 5 m) with weights w_p exp(-e_pq) w_q; the exchanged
region is the one with the largest clique weight; threshold and minimum area are free values ("around the top 0.1% of
the affinity"; "a few tens of keyframes in sequence"). SOLiD (github.com/sparolab/SOLiD, `solid-descriptor` 2.1.0, C++
core with Python binding; its pure-Python core was read) and KISS-Matcher (`kiss-matcher` 1.0.2) are on PyPI. All
three were read before use (no network or process calls); they are in the optional extra `commerge` of
pyproject.toml (with `rosbags` for the MCD bags); source copies under data/work/demos/commerge/ext/.

**Not reproducible here:** their sessions (FAST-LIO2 + SOLiD SLAM on the NTU bags, with their drift and keyframes) and
the network part (t_comm over WiFi). Our sessions carry their true poses (no drift), so an alignment error here
measures the inter-robot transform only, not the paper's e_rmse with SLAM drift.

## 2. C2: their front part on the Boreas freeway

### 2.1 Setting

- **Map:** the 22,003 keyframes of our freeway map (`configs/splits/freeway/map.csv`, one per 2 m of the southbound
  drive `boreas-2025-07-18-16-24`, 57.4 km), with their true poses (map builder). Per keyframe: SOLiD (R-SOLiD 40 +
  A-SOLiD 60 values) of the de-skewed scan, and the scan itself for the registration.
- **Queries:** every 2nd scan of the southbound drive `boreas-2025-08-13-11-52` (same direction, 2,840 of 5,679) and of
  the northbound drive `boreas-2025-08-13-07-54` (opposite direction, 2,895 of 5,790; sets FB, FC, FE); all 615 scans
  of Glen Shields set E (`boreas-2022-08-05-15-01`) as the guard. The small pass (203 scans, every 28th of FA) is a
  subset of the full pass. Direction and distance to the map drive: `fw-direction-perscan.csv`.
- **Method per query** (`scripts/commerge/cm_lib.py`, `cm_query.py`): SOLiD of the de-skewed scan; cosine similarity
  of the R-SOLiD against all 22,003 keyframes, top 1; KISS-Matcher (voxel 0.5 m) of the query scan against the top-1
  keyframe scan, then small-GICP (voxel 0.5 m, correspondence 2 m), with the calls and values of Commerge's
  `merge.register`; points closer than 3 m dropped, as Commerge's submaps. Pose = keyframe pose x relative pose. The
  method sees the scan points and the map; the truth only enters the evaluator (`cm_eval.py`).
- **SOLiD values for the Boreas LiDAR** (not tuned): field of view -25 to +15 deg (measured on one scan), 128
  elevation bins ("about the number of rings", SOLiD's configuration guide), the released defaults otherwise (60
  angle bins, 40 range bins, 3-80 m, voxel 0.4 m).
- **Free values, chosen on Glen Shields validation** (map: our outbound map, 2,237 keyframes; 414 in-map queries of
  sets A, B, B2, C, D and 109 not-in-map queries of set E; `cm_thresholds.py`, rule written before the sweep): an
  answer needs SOLiD similarity >= 0.9119 and KISS-Matcher inliers >= 26 (the pair with no wrong place and no
  not-in-map answer and the most found). There the front part finds 309 of 414 (ours, reference without the object
  check: 391). Lower inlier thresholds add up to 6 found and 1-13 not-in-map answers (`cm-thresholds-sweep.csv`);
  wrong retrievals get at most 7 inliers on Glen Shields, right ones at least 13.
- **Rows:** the KISS-Matcher pose; the pose after GICP (the paper's coarse-to-fine registration; same acceptance);
  and, labelled post hoc, GICP with the extra rule "GICP converged" (seen after the small pass: all 4 wrong answers
  there had a GICP that did not converge; on Glen Shields validation the rule changes nothing, 309 found).

### 2.2 Results (`tables/cm-summary-c2.md`)

| Queries | n | Recall@1, 5 m rule | Recall@1, 15 m rule | top 1 at the right place (within 15 m of the keyframe nearest to the truth) | front part, KISS-Matcher pose | with GICP | with GICP, only if converged (post hoc) | ours (stored) |
|---|---|---|---|---|---|---|---|---|
| same direction (FA) | 2,840 | 1,501 / 2,840 = 0.529 | 1,560 / 2,840 = 0.549 | 1,558 = 0.549 | 1,614 / 0 / 43 / 1,183 | 1,614 / 0 / 43 / 1,183 | 1,614 / 0 / 3 / 1,223 | 2,759 / 0 / 0 / 81 |
| opposite, all | 2,895 | 8 / 111 = 0.072 | 8 / 294 = 0.027 | 30 = 0.010 | 42 / 0 / 72 / 2,781 | 42 / 0 / 72 / 2,781 | 42 / 0 / 9 / 2,844 | 1,455 / 2 / 0 / 1,438 |
| opposite, 0-15 m | 295 | 8 / 111 = 0.072 | 8 / 294 = 0.027 | 8 = 0.027 | 8 / 0 / 6 / 281 | 8 / 0 / 6 / 281 | 8 / 0 / 0 / 287 | 283 / 0 / 0 / 12 |
| opposite, 15-30 m | 477 | - (no keyframe within 5 m) | - | 5 = 0.010 | 7 / 0 / 7 / 463 | 7 / 0 / 7 / 463 | 7 / 0 / 1 / 469 | 379 / 0 / 0 / 98 |
| opposite, 30-50 m | 1,999 | - | - | 16 = 0.008 | 27 / 0 / 58 / 1,914 | 27 / 0 / 58 / 1,914 | 27 / 0 / 8 / 1,964 | 778 / 2 / 0 / 1,219 |
| opposite, over 50 m | 124 | - | - | 1 = 0.008 | 0 / 0 / 1 / 123 | 0 / 0 / 1 / 123 | 0 / 0 / 0 / 124 | 15 / 0 / 0 / 109 |

Classes: found / near / wrong place / no answer. "-": no query of the band has a map keyframe within 5 (15) m, so
their Recall@1 is not defined there; the "right place" column is defined everywhere.

- **Guard:** the front part answers 6 of 615 Glen Shields scans against the freeway map (all false, 22-63 km away,
  27-31 inliers; none with a converged GICP); ours 0.
- **Pose accuracy of found answers** (median): same direction KISS-Matcher 0.094 m / 0.085 deg, after GICP 0.076 m /
  0.048 deg; ours 0.083 m / 0.059 deg. Opposite direction (42 found): 0.127 m / 0.222 deg, after GICP 0.101 m / 0.087
  deg; ours 0.097 m / 0.107 deg. GICP refines the pose but changes no class here.
- **Where the front part loses** (same direction): the top 1 is at the right place for 1,558 scans; 1,557 of them are
  answered and found. All other losses (1,182 no answer, 43 wrong place) are wrong retrievals; 57 scans are found from
  a top 1 15-26 m away. The wrong-place answers have 26-60 inliers (median 35): a 57 km freeway repeats its geometry
  well enough for KISS-Matcher.
- **Overlap of the two methods:** same direction, the front part finds 37 scans that ours does not (ours 1,182 that
  the front part does not); opposite direction 17 (ours 1,430).
- **ORACLE diagnosis** (every 10th opposite-direction scan, 579; `cm_oracle.py`, `tables/cm-oracle-fw-opp.csv`):

| Opposite direction | scans | nearest map keyframe, median distance | its rank in the SOLiD order of 22,003, median | nearest keyframe in the SOLiD top 1 / 10 / 100 | KISS-Matcher against the nearest keyframe: found | of these, with >= 26 inliers |
|---|---|---|---|---|---|---|
| 0-15 m | 60 | 7.6 m | 3,540 | 1 / 1 / 6 | 60 | 60 |
| 15-30 m | 95 | 20.1 m | 8,396 | 0 / 0 / 2 | 95 | 89 |
| 30-50 m | 400 | 40.9 m | 7,017 | 0 / 5 / 14 | 366 | 249 |
| over 50 m | 24 | 102.6 m | 7,222 | 0 / 0 / 0 | 7 | 3 |

  With a perfect retrieval, KISS-Matcher would register 521 of 555 scans at 0-50 m within 2 m and 5 deg (398 with the
  inlier threshold); SOLiD puts the true keyframe at a random rank. So the retrieval is the whole loss on the other
  carriageway: R-SOLiD is a range histogram around the sensor, and 30-50 m across the median the ranges change.

**Their retrieval metrics** (paper Table 10 form; SOLiD top 1, 5 m rule, ranked by the top-1 similarity;
`cm_pr.py`, `tables/cm-pr.md`; the paper reports 0.587 / 0.587 / 0.608 and 0.351 / 0.740 / 0.689 on NTU):

| Queries | N_GT (a map keyframe within 5 m) | Recall@1 | AUC | F1 max |
|---|---|---|---|---|
| freeway, same direction | 2,840 | 0.529 | 0.456 | 0.565 |
| freeway, opposite direction | 111 | 0.072 | 0.001 | 0.016 |
| Glen Shields validation (in map) | 408 | 0.740 | 0.710 | 0.764 |
| Venman V-01 -> V-02 | 1,053 | 0.122 | 0.039 | 0.122 |
| Venman V-02 -> V-03 | 671 | 0.082 | 0.004 | 0.061 |

### 2.3 Time and storage

Time per query, median (95th percentile), one process per query with 4 threads for KISS-Matcher and GICP, three
processes at once, machine shared with other agents (load average 40-100 on 16 cores):

| Queries | SOLiD, ms | retrieval, ms | KISS-Matcher, ms | GICP (when run), ms | sum, ms |
|---|---|---|---|---|---|
| same direction | 14.4 (31.9) | 12.6 (29.1) | 945 (1,768) | 149 (414) | 1,076 (2,022) |
| opposite direction | 15.4 (35.6) | 16.0 (39.1) | 1,102 (2,244) | 425 (1,258) | 1,201 (2,611) |
| guard | 12.5 (30.5) | 16.3 (33.3) | 1,008 (1,572) | 410 (887) | 1,153 (1,946) |
| ours (stored run `lv-ho-fw`), same / opposite | extraction 260 / 249 ms (CPU extractor) | | | | engine 11.5 / 15.6 ms (GPU) |

With the machine quieter (15:29, load average 5-13; one process, 4 threads; 51 same-direction scans, every 113th of
the drive, `raw/timing-fa-idle/`): SOLiD 7.9 ms, retrieval 3.9 ms, KISS-Matcher 466 ms (95th percentile 839 ms),
GICP 53 ms, sum 548 ms median (971 ms). Ours on the idle machine (docs/scale_plan.md 10.2, item L11): engine 7.2 ms
median on the freeway map. Not an exclusive-lock measurement.

| Method | What the map holds | Size | per km |
|---|---|---|---|
| front part | SOLiD descriptors, 448 B each (paper's size) | 9.9 MB | 0.17 MB |
| front part | keyframe scans for the registration (beyond 3 m, voxel 0.5 m, 12 B per point; median 44,551 points per keyframe) | 11.96 GB | 209 MB |
| ours | 626,189 object positions (12 B) + 3,777,411 keyframe observations (8 B) + keyframe poses (48 B) | 38.8 MB | 0.68 MB |
| ours | the triple index built from them on the GPU (docs/scale_plan.md 10.2) | 357 MB | 6.2 MB |

## 3. C3: our method on their data

### 3.1 MCD NTU: not run

All files the comparison needs (Livox Mid-70 bags of ntu_day_01, 02, 10: 1.03 GB; pose_inW.csv; the vehicle's
calibration file) are public on Google Drive without a login, but every request since 14:10 returns "Google Drive -
Quota exceeded" (also for the 1 kB calibration file and for the annotated scans `inL_labelled.zip`); other Drive files
download from this machine. No mirror exists (the site, its GitHub repository and a web search were checked). A retry
loop tries every 30 minutes for 30 hours (`scripts/commerge/mcd_fetch.sh`, log `logs/mcd_fetch.log`). The C3 code for
MCD is written but **not tested on MCD data** (`mcd_lib.py`: bz2 bag reading with `rosbags`, CustomMsg parser, de-skew
with the true motion inside the sweep, query frame = the VN100 body frame turned by 180 deg about x; `mcd_prep.py`: one
keyframe per metre; `mcd_run.py`, `mcd_merge.py`: as for Venman below). It ran end to end on a synthetic bz2 bag of two
sessions (CustomMsg sweeps, pose_inW.csv, a calibration YAML; prep, SOLiD, objects, map, front part, table); the
synthetic points land within 0.25 m (99th percentile) of the synthetic world. The real calibration file's layout is
unknown (`load_extrinsic` looks for a 4x4 matrix under a key that contains "mid70"). Commands in section 9.

### 3.2 Wild-Places Venman instead

Venman is one of the paper's five public datasets (Table 2, "Submap" input; merged qualitatively in Fig. 17, V02-V03
among the pairs; no numbers). On disk: the WildScenes clouds of V-01, V-02, V-03 (one cloud = one keyframe; 1,080,
1,100, 2,407 clouds; 90,000-100,000 points each), with the cross-dataset work's truth and levelling (from the scan
only; docs/cross_dataset.md). Pairs: **tune V-01 -> V-02** (thresholds of the front part, the full stage's two free
values), **report V-02 -> V-03** (the paper's 6-month pair; every 2nd V-03 cloud, 1,204, for both methods).

- **Inputs, identical for both methods:** the levelled cloud of each keyframe. Ours: today's objects with the frozen
  Boreas values (the cross-dataset extraction; V-03 extracted the same way), landmark map of the map session by the
  Boreas map builder (0.6 m, seen twice), the frozen reference `ours_gpu_tri_comb_lv2o3` (`configs/limits/lv_ho_fw.toml`)
  unchanged. Front part: SOLiD with the field of view of the levelled clouds (-26 to +46 deg, 1st-99th percentile of one
  cloud) and max range 40 m (the clouds reach 32 m; 99th percentile), otherwise as on Boreas; KISS-Matcher + GICP as
  on Boreas. No sensor adaptation of our front-end.
- **Front part thresholds on the tune pair** (no wrong place, most found): SOLiD >= 0.9570, inliers >= 9. Full stage
  (release recipe, grid on the tune pair, `cm-mcd-merge-grid-*.json`): threshold at the 99.0th percentile of the
  affinity, minimum area 50 cells (99.5 / 99.9 and 300 / 2,000 gave no region or no registration).
- **One alignment of the two sessions:** robot B's session is moved by a secret rigid transform G (yaw uniform, 100-300
  m; seed 20261126). Per method, every accepted answer gives T_A_B = T_A_q P_k^-1; one robust transform from all of
  them (consensus on B's keyframe positions within 2 m, then a least-squares fit; `mcd_merge.robust_mean`). Error of
  the transform, and the RMSE of B's keyframe positions after the merge (stand-in for e_rmse; B's poses are true, so
  no SLAM drift is in it). The full stage gives its own one transform.

### 3.3 Results (`tables/cm-summary-c3-*.md`, per-query tables `cm-mcd-venman_*.csv`)

| Pair | keyframes run (map keyframe within 5 m / 15 m) | Recall@1, 5 m rule | Recall@1, 15 m rule | ours | front part, KISS-Matcher | with GICP | registration success of the front part (2 m, 5 deg) | objects per keyframe, median (p10-p90) | found again at the true pose (0.8 m), median (ORACLE) |
|---|---|---|---|---|---|---|---|---|---|
| V-01 -> V-02 | 1,100 (1,053 / 1,100) | 128 / 1,053 = 0.122 | 164 / 1,100 = 0.149 | 475 / 1 / 0 / 624 | 128 / 13 / 0 / 959 | 139 / 2 / 0 / 959 | 134 of 342 attempts; 110 of 121 with a true top 1 | 213 (118-272) | 0.59 |
| V-02 -> V-03 | 1,204 (671 / 682) | 55 / 671 = 0.082 | 66 / 682 = 0.097 | 227 / 0 / 0 / 977 | 39 / 5 / 1 / 1,159 | 44 / 0 / 1 / 1,159 | 44 of 208 attempts; 41 of 49 with a true top 1 | 211 (153-269) | 0.47 |

Ours answers 476 and 227 keyframes, 475 and 227 of them found (registration success 99.8% and 100% of answers).
Overlap: V-01 -> V-02 front only 8, ours only 355, both 120; V-02 -> V-03 front only 14, ours only 202, both 25.
Only 671 of the 1,204 V-03 keyframes have a V-02 keyframe within 5 m (the sessions overlap in part).

| Pair | method | answers used / all | transform error | RMSE of B's keyframes after the merge | bytes exchanged |
|---|---|---|---|---|---|
| V-01 -> V-02 | ours | 476 / 476 | 0.27 m, 0.02 deg | 0.26 m | B's objects 2.76 MB (230,271 x 12 B; 2.5 kB per keyframe), or A's map 2.06 MB |
| V-01 -> V-02 | front part | 134 / 141 | 0.23 m, 0.02 deg | 0.23 m | descriptors 0.98 MB + both scans of the 141 accepted matches 71.6 MB (voxel 0.4 m, 16 B per point) |
| V-01 -> V-02 | full matching stage (release, HiGHS) | 19 of its 21 clique pairs within 5 m; 5 + 7 scans exchanged | runs: 1.25 m, 7.49 m, 12.98 m; 9 repeats on the same submaps: 8 at 1.26 m, 1 at 3.78 m | 1.81 m (repeat median); 12.87 m in the last run | descriptors 0.98 MB + 2.9 MB of scans (0.9 MB at the paper's 1 m voxels) |
| V-02 -> V-03 | ours | 227 / 227 | 0.35 m, 0.02 deg | 0.31 m | B's objects 3.01 MB, or A's map 2.31 MB |
| V-02 -> V-03 | front part | 44 / 45 | 0.38 m, 0.04 deg | 0.39 m | descriptors 1.03 MB + 21.7 MB of scans |
| V-02 -> V-03 | full matching stage | 0 of its 32 clique pairs within 5 m; 8 + 4 scans | no transform (KISS-Matcher failed in 10 of 10 runs) | - | descriptors 1.57 MB + 3.0 MB of scans |

Time per query (median, shared machine): front part SOLiD 3.5-3.7 ms, retrieval 0.07 ms, KISS-Matcher 0.70 s, GICP
0.37-0.47 s; ours extraction 127-172 ms (CPU, cached times), engine 31-41 ms (GPU). Full stage: affinity 0.1 s,
steps (A)-(C) with HiGHS 1.6-3.2 s, submap registration 1.2-2.9 s.

Their published numbers for the same pairs: none (Venman is qualitative in the paper). For scale, their NTU d_exch is
2.9-3.9 MB per pair (descriptors and scans), the order of the full stage here (3.9-4.6 MB), and their e_rmse 1.8-2.6 m
(with SLAM drift, other protocol).

## 4. C4: where each method wins, and why

- **Recognition, both datasets: ours.** Same direction 2,759 against 1,614 of 2,840 (97.1% against 56.8%), other
  carriageway 1,455 against 42 of 2,895, Venman 475 against 128 and 227 against 39. The front part's limit is the
  retrieval: one 448-byte histogram per keyframe gives Recall@1 0.53 (same direction), 0.07 (opposite, 0-15 m) and
  0.08-0.12 (Venman); its registration is strong (1,557 of 1,558 right retrievals found; ORACLE 93% across 15-50 m).
  Our objects are found again at the true pose at 0.47-0.59 (Venman) and the triples carry the place, so retrieval
  and pose come from the same evidence.
- **Wrong answers: ours.** 0 wrong place in every run against 43 + 72 on the freeway (1.5% and 2.5%), 1 on Venman, and 6
  guard answers against 0. A threshold on inliers chosen on a 4.5 km map does not transfer to 57 km: look-alike
  freeway places reach 26-60 inliers. (Post hoc, requiring a converged GICP leaves 3 + 9 wrong.)
- **Cost per query and map: ours.** 12-16 ms engine (GPU) against 1.1-1.2 s on 4 CPU threads (KISS-Matcher 85% of
  it). The front part must keep every keyframe scan for its registration: 12 GB for the freeway, 300 times our 39 MB.
- **Bytes per keyframe: Commerge.** 448 B of descriptor against about 2.5 kB of objects (213 objects x 12 B) per
  keyframe. But SOLiD alone gives no pose: every match the front part accepts costs two scans (about 0.5 MB at 0.4 m
  voxels), and the full stage exchanges a few scans for one transform. Ours exchanges no scan: B's objects (2.8-3.0 MB
  for a whole Venman session, or A's map of 2.1-2.3 MB) give a pose per keyframe, and one merge from all answers is
  0.26-0.31 m accurate. The full stage spent 3.9-4.6 MB and gave 1.26 m (unstable over runs) or no merge.
- **Online map merging between robots:** our method fits the Commerge setting directly: robots send compact objects
  (or the map holder sends its object map), every keyframe gets its own checked pose, and a wrong answer is rare, so
  the merge needs no region selection, no solver and no scan exchange. Commerge's selection makes few scans suffice
  when its affinity region is right; on Venman V-02 -> V-03 the region was wrong.

## 5. Caveats

- MCD NTU, the brief's dataset, was not run (Google Drive quota). Venman stands in; the paper has no numbers there, so
  no reproduction of their published numbers was possible. Their NTU numbers stay unverified.
- Front part = our implementation of their front part with their released components and values (SOLiD core,
  KISS-Matcher, small-GICP calls of `merge.register`); per-query single-scan retrieval is not how Commerge is used (it
  merges sessions); the full stage (section 3) is the real Commerge path, run with HiGHS instead of Gurobi.
- Freeway keyframes are every 2 m (paper: 1 m); queries every 2nd scan of each drive (a subset, same scans for ours).
- SOLiD values per sensor were set from the field of view, not tuned; a better SOLiD setting may exist. The two
  front-part thresholds come from Glen Shields validation (freeway) and the Venman tune pair; the post-hoc GICP rule
  was seen on the freeway small pass.
- KISS-Matcher + GICP on the same submaps is not deterministic (section 3.3); per-query numbers are single runs.
- Times mostly under heavy load (load average 40-100 on 16 cores, other agents); one quieter sample of 51 scans
  (section 2.3); no exclusive-lock measurement. Our extraction time is the CPU extractor's cached time; the GPU
  extractor (0.7 ms) was not run here.
- Venman truth: the forest work found a constant 0.48 m offset between the truths of two Venman sessions in the
  TreeLoc++ data (V03/V04; item D1). Not checked for the WildScenes truths used here; merge errors of 0.2-0.4 m may be
  near such a floor.
- The alignment RMSE is not the paper's e_rmse: our sessions have true poses (no drift); robot B's frame is a
  synthetic rigid move.
- Glen Shields validation for ours (391 of 414) is the reference without the object check (ref2).

## 6. Not done, not verified

- MCD NTU (C3 as briefed): blocked; code untested on MCD data; the Livox mounting (extrinsic), frames and time stamps
  are taken from the MCD manual, not checked on data.
- AUC and F1 max only for the SOLiD retrieval (not for ours: our refused queries keep no ranked hypothesis in these
  runs); no t_comm.
- No idle-machine timing; no GPU timing of our extractor in these runs.
- The full matching stage was not run on the freeway (one merge per drive pair is not a per-query comparison).
- Kimera-Multi and HeLiPR (paper datasets with numbers) were not tried (HeLiPR needs a form; Kimera-Multi not checked).

## 7. Disk

New files: 5.1 GB under data/work/demos/commerge/ (Venman keyframe points as memory-mapped arrays 4.8 GB, engine
caches of the Venman maps 236 MB, source copies 111 MB, SOLiD maps 14 MB, raw rows and tables 15 MB), plus the
`commerge` extra in the worktree's environment. Nothing downloaded from MCD.

## 8. Running in the background after this report

`scripts/commerge/mcd_fetch.sh` (retry loop, every 30 minutes until 2026-11-27 20:10; at most 1.05 GB). Since 15:35
it writes to the external drive, /media/leonard/T9/ellipse-recog/datasets/mcd/ (exFAT; bags and CSV files only;
`mcd_lib.MCD` reads from there), and refuses a download when that drive has less than 50 GB free. Nothing had been
downloaded to data/datasets/mcd (its empty folders were removed). Stop the loop with `pkill -f mcd_fetch.sh`. The relaxed budget (100 GB) changes nothing here: the files are refused, not too large, and
no pair was cut for space. The Ouster bags of the same sequences (26 GB) are not needed (the paper uses the Livox).

## 9. Files and commands

Code: `scripts/commerge/` (cm_lib, cm_map, cm_query, cm_eval, cm_thresholds, cm_oracle, cm_report, cm_report_c3, cm_pr,
mcd_lib, mcd_prep, mcd_run, mcd_merge, venman_prep and the shell launchers). No file under `src/` changed.

Per-query tables (`data/work/demos/commerge/tables/`): `cm-gs-val.csv`, `cm-fw-same.csv`, `cm-fw-opp.csv`,
`cm-fw-gse.csv` (columns: top1, sim1, top1_dist, kf_dist, r1_5 / gt_5 / r1_15 / gt_15 / r1_place, inliers, gicp_ok,
te_ / re_kiss, te_ / re_gicp, acc, cls_kiss, cls_gicp, cls_conv, times, and on the freeway direction, near_map_m and
`ours` = column `obj` of fw-direction-perscan.csv), `cm-oracle-fw-opp.csv`, `cm-thresholds-sweep.csv`,
`cm-mcd-venman_V-01-venman_V-02.csv`, `cm-mcd-venman_V-02-venman_V-03.csv` (both methods per keyframe),
`cm-mcd-merge-*.json`, `cm-summary-c2.md`, `cm-summary-c3-*.md`. Raw rows: `raw/<pack>/*.jsonl`. Values:
`thresholds.json` (freeway), `thresholds_venman.json`, `merge_values_venman.json`.

    # C2
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/commerge/cm_map.py --split outbound
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/commerge/cm_map.py --split freeway --procs 10
    bash scripts/commerge/cm_run.sh gs-val 2
    env -u PYTHONPATH uv run python scripts/commerge/cm_thresholds.py
    bash scripts/commerge/cm_full.sh            # fw-gse, fw-same and fw-opp every 2nd scan, ORACLE
    for t in gs-val fw-same fw-opp fw-gse; do env -u PYTHONPATH uv run python scripts/commerge/cm_eval.py --tag $t; done
    env -u PYTHONPATH uv run python scripts/commerge/cm_report.py
    env -u PYTHONPATH uv run python scripts/commerge/cm_pr.py
    # C3 on Venman (MCD: mcd_prep.py --seq ntu_day_01|02|10, then the same with the ntu_* names)
    for s in V-01 V-02 V-03; do env -u PYTHONPATH uv run python scripts/commerge/venman_prep.py --session $s; done
    for s in V-01 V-02 V-03; do env -u PYTHONPATH uv run python scripts/commerge/mcd_run.py solid --seq venman_$s; done
    for s in V-01 V-02; do env -u PYTHONPATH uv run python scripts/commerge/mcd_run.py map --seq venman_$s; done
    bash scripts/commerge/cm_ours.sh venman_V-01 venman_V-02; bash scripts/commerge/cm_ours.sh venman_V-02 venman_V-03
    bash scripts/commerge/cm_c3front.sh venman_V-01 venman_V-02 3
    bash scripts/commerge/cm_c3front.sh venman_V-02 venman_V-03 3 --every 2
    env -u PYTHONPATH uv run python scripts/commerge/mcd_run.py thresholds --map venman_V-01 --query venman_V-02
    env -u PYTHONPATH uv run python scripts/commerge/mcd_merge.py --map venman_V-01 --query venman_V-02 --grid
    bash scripts/commerge/cm_c3merge.sh venman_V-01:venman_V-02 venman_V-02:venman_V-03
