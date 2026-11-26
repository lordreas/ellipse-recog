# Commerge: their matching stage on our data, our method on their data (agent "commerge", 2026-11-26)

Status: in progress.

## C1. The paper and the code

Paper: H. Kim, J. Choi, J. Kim, G. Yang, S. Jeong, H. Lim, Y. Cho, "Commerge: Communication-Efficient, Robust and
Fast LiDAR Map Merging Framework for Multi-Robot Coordination in Resource-Constrained Scenarios", arXiv 2606.25386v1
(24 June 2026; IJRR 2026 according to the code release). Read in full (49 pages, pdftotext copy in the session's
scratch folder).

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
  correct within 5 m in ground truth", Commerge docs/GUIDE.md; SOLiD slam/config/GUIDE.md: "within 5 m"). We use 5 m
  as "their rule".
- Registration (Table 11 only, Kimera-Multi Tunnel): success = RTE < 2 m and RRE < 5 deg (the limits of our "found");
  success rate = successes / attempts; RTE and RRE are means over the successes.

**Their published numbers for MCD NTU (Livox Mid-70, the "non-repetitive" sensor; not the Ouster).**

| Pair | SOLiD Recall@1 / AUC / F1 max (Table 10) | e_rmse Commerge / KISS-Matcher map-level (Table 3) | d_exch Commerge / KISS-Matcher / baselines (Table 4) | t_comm Commerge (Table 4) |
|---|---|---|---|---|
| NTU 01-02 | 0.587 / 0.587 / 0.608 | 1.783 m / 0.679 m | 2.9 MB / 5.5 MB / 252.4 MB | 3.449 s |
| NTU 01-10 | 0.351 / 0.740 / 0.689 | 2.594 m / 1.817 m | 3.9 MB / 7.5 MB / 332.0 MB | 4.637 s |

Ablation on NTU 01-10 (Table 8): step (A) alone 1.826 m, 24.1 s, 20.3 MB; (A)+(B)+(C) 1.792 m, 4.637 s, 3.9 MB.
The earlier summary in the brief is confirmed (Recall@1 0.351 on NTU 01-10; d_exch 2.9 against 252.4 MB on NTU
01-02); add: the NTU sensor is the Livox Mid-70 (70.4 deg circular field of view, one non-repetitive line, 9,984 points
per 0.1 s sweep).

**Code release.** Public: github.com/sparolab/Commerge (BSD 3-Clause; commit 545b29c of 2026-11-22; Python and a C++
port). The PyPI package `commerge` 2.1.0 is identical to the repository's python/ folder (file by file). It runs
**without Gurobi**: the two problems are also written as MILPs for SciPy's HiGHS (`--solver highs`, "returns the same
selection, only slower on the largest regions"). So the full matching stage can be run here with a free solver. The
release differs from the paper in its defaults: the affinity is the cosine similarity of R-SOLiD (higher = more
similar; example threshold 0.96) instead of the L2 distance; step (C) uses a distance mismatch of at most 3 m (paper
5 m) with weights w_p exp(-e_pq) w_q; the exchanged region is the one with the largest clique weight. SOLiD
(github.com/sparolab/SOLiD, `solid-descriptor` 2.1.0, C++ core with Python binding) and KISS-Matcher
(`kiss-matcher` 1.0.2) are on PyPI. All three were read before use; they live in the optional extra `commerge` of
pyproject.toml; the source copies are under data/work/demos/commerge/ext/.

**Not reproducible without more work:** their sessions (FAST-LIO2 + SOLiD SLAM on the NTU bags, with their drift and
keyframes); the network part (t_comm over WiFi). We give each session its ground-truth poses (no drift), so an
e_rmse here measures the inter-robot transform only.
