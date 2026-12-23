# Check of the MulRan ground truth behind the near answers (2026-12-23)

**Question.** Ours (single scan, final design) gives 5,364 near answers on MulRan across sessions (DCC02 2,126,
Riverside02 1,296) and on Sejong02 (1,942): 2 to 15 m from the ground truth, never turned, one offset per 200 m area,
the same offset vectors as BEVPlace++ within 0.3 m (facts of `facts_round2.md` Q15). Two readings: (1) the ground
truths of the two sessions are offset against each other locally; (2) the query drove in another lane, the truth is
right, and both methods answer on the map lane. This document decides between them with the scans.

**Answer.** Reading (1), on all three sequences. At the ground-truth pose the query scan and the map scan do not fit
(median fitness 0.16-0.20); at our answer they fit (0.81-0.85). GICP started from the truth moves by the offset (median
3.2-4.6 m) to the pose of our answer; GICP started from our answer moves by 0.07-0.09 m. For 95-99% of the sampled near
answers both starts end at the same pose, and that pose lies within 1 m of our answer in every one of them and within
1 m of the truth in none. Taken as truth, the registered pose makes every sampled near answer of ours and of
BEVPlace++ a found answer (within 2 m and 5 deg). Over every query with a near answer: of 5,364 near answers of ours, 5,150 have a registration where both starts agree, and all 5,150 are found against the registered pose; BEVPlace++: 4,314 of its 4,494 counted near answers become found, 180 stay near.

**Scope.** Evaluation of the truth only. The registration is no part of any method, and no stored result changes.
Code: [truth_check.py](../scripts/paper_tables/truth_check.py) (sample, registration),
[truth_table.py](../scripts/paper_tables/truth_table.py) (tables). Outputs: `data/work/demos/paper_tables/truth_check/`
(`samples.parquet`, `all.parquet`, `truth_check.md`, `truth_check.json`). Rows: `data/work/demos/paper_tables/rows/`
(docs/paper_tables.md). Scans: MulRan on the NAS (`/mnt/ugnas/Datasets/mulran`, read only).

## 1. Method

- **Terms.** Found = within 2 m and 5 deg (full 3-D angle) of the reference pose; wrong = beyond 15 m; near = every
  other answer. Truth = the stored ground truth (MulRan `global_pose.csv` with the base-to-Ouster transform, the poses
  of every stored table).
- **Sample.** 100 near answers of ours per sequence (DCC02, Riverside02, Sejong02), spread over the 200 m cells of the
  true query position (round robin over the cells, random within a cell, fixed seed); control: 33-34 found answers
  per sequence with the same rule. 400 queries.
- **Scans.** The query scan, and the map scan (DCC01, Riverside01, Sejong01) whose true position is nearest to the
  answered position. Points as the methods read them (sensor frame, points within 1 m removed).
- **Registration.** GICP of the library and settings of the repository's scan-to-scan odometry (`small_gicp.align`,
  `xs.odometry_at`: voxels 0.25 m, correspondences within 1 m, 30 iterations), preceded by two coarse stages so that
  a start several metres off can move: voxels 1.0 m with correspondences within 5 m (40 iterations), then 0.5 m within
  2 m (30). Two starts per query: (a) the relative pose given by the two ground-truth poses, (b) the relative pose given
  by our answer and the map scan's ground truth.
- **Fitness** = share of the query points (0.25 m voxels) with a map point within 0.5 m.
- **Counted** = both starts end at the same pose (within 0.5 m and 1 deg). Registered pose = the end pose of the start
  with the higher fitness, moved into the world with the map scan's ground truth. Offset = registered position minus
  the true position.
- **All near answers.** The same registration for every query with a near answer of ours (single scan) or of
  BEVPlace++ on the three sequences (5,988 queries); start (b) from ours' answer where ours answered, else from
  BEVPlace++'s answer.

## 2. Sample: where each start converges

| Sequence | Class | Samples | Both starts agree | Fitness at truth / at answer (median) | Fitness after registration (median) | Start (a) moved (median m) | Start (b) moved (median m) | Offset truth -> registration, median length (m) | Offset z (median m) / yaw (median deg) | Residual of our answer to the registration, median / 90% (m; deg) |
|---|---|---|---|---|---|---|---|---|---|---|
| DCC02 | near | 100 | 95 (95%) | 0.20 / 0.85 | 0.86 | 4.13 | 0.09 | 4.09 | -0.13 / 0.19 | 0.09 / 0.24; 0.30 / 1.17 |
| DCC02 | found | 34 | 34 (100%) | 0.47 / 0.84 | 0.85 | 1.36 | 0.11 | 1.36 | -0.05 / 0.25 | 0.11 / 0.17; 0.40 / 0.55 |
| Riverside02 | near | 100 | 99 (99%) | 0.18 / 0.81 | 0.81 | 4.59 | 0.08 | 4.59 | 0.11 / 0.74 | 0.08 / 0.17; 0.49 / 1.20 |
| Riverside02 | found | 33 | 33 (100%) | 0.55 / 0.83 | 0.84 | 0.70 | 0.08 | 0.63 | 0.05 / 0.13 | 0.08 / 0.16; 0.43 / 0.62 |
| Sejong02 | near | 100 | 98 (98%) | 0.16 / 0.82 | 0.83 | 3.22 | 0.07 | 3.22 | -0.07 / 0.31 | 0.07 / 0.13; 0.36 / 0.63 |
| Sejong02 | found | 33 | 33 (100%) | 0.78 / 0.82 | 0.83 | 0.11 | 0.07 | 0.11 | 0.00 / -0.05 | 0.07 / 0.10; 0.44 / 0.65 |

- Near answers: at the truth the scans overlap little (fitness 0.16-0.20); at our answer they overlap as well as found
  answers do (0.81-0.85). Start (a) moves by the full offset; start (b) stays (0.07-0.09 m). The registered pose is
  within 0.1 m (median; 90% value 0.13-0.24 m) and 0.3-0.5 deg of our answer.
- Found answers (control): both starts agree in 100/100; the registration is again within 0.1 m of our answer; the
  truth is 0.1 m (Sejong02), 0.6 m (Riverside02) and 1.4 m (DCC02) away from it. So the same offset field also lies
  under the found answers; there it is below 2 m.
- Offset height and heading: median -0.13 to 0.11 m and 0.2-0.7 deg; the offset is a horizontal shift.
- **Direction of the offset** (near samples, against the driving direction of the query): DCC02 along / across the
  road median 2.4 / 2.8 m; Riverside02 0.7 / 4.6 m (across in 90% of samples); Sejong02 0.3 / 3.2 m (across in all).
  A shift across the road looks like a lane change, but a lane change would leave the truth right and the scans would
  fit at the truth. They do not: the registration puts the query where our answer is, not where the truth is.

Which pose the counted registrations support:

| Sequence | Class | Counted samples | Registration nearer to the answer than to the truth | Registration within 1 m of the answer | Registration within 1 m of the truth |
|---|---|---|---|---|---|
| DCC02 | near | 95 | 95 | 95 | 0 |
| DCC02 | found | 34 | 34 | 34 | 12 |
| Riverside02 | near | 99 | 99 | 99 | 0 |
| Riverside02 | found | 33 | 31 | 33 | 23 |
| Sejong02 | near | 98 | 98 | 98 | 0 |
| Sejong02 | found | 33 | 29 | 33 | 31 |

**Samples where the two starts disagree (8 of 400, not counted):** 

- DCC02 6188 (near, te 4.5 m): fitness at truth 0.17, at answer 0.37; after (a) 0.34, (b) 0.55; moved (a) 8.21 m, (b) 1.11 m; apart 12.27 m / 1.64 deg
- DCC02 6108 (near, te 6.1 m): fitness at truth 0.13, at answer 0.53; after (a) 0.28, (b) 0.53; moved (a) 2.57 m, (b) 0.13 m; apart 5.63 m / 4.61 deg
- DCC02 6158 (near, te 5.7 m): fitness at truth 0.16, at answer 0.51; after (a) 0.34, (b) 0.53; moved (a) 3.05 m, (b) 0.24 m; apart 6.70 m / 1.22 deg
- DCC02 6229 (near, te 4.8 m): fitness at truth 0.19, at answer 0.51; after (a) 0.36, (b) 0.53; moved (a) 6.07 m, (b) 0.24 m; apart 9.29 m / 0.92 deg
- DCC02 6245 (near, te 4.5 m): fitness at truth 0.18, at answer 0.49; after (a) 0.36, (b) 0.56; moved (a) 3.32 m, (b) 0.54 m; apart 5.67 m / 0.65 deg
- Riverside02 2872 (near, te 10.9 m): fitness at truth 0.10, at answer 0.65; after (a) 0.13, (b) 0.66; moved (a) 9.30 m, (b) 0.11 m; apart 8.16 m / 17.98 deg
- Sejong02 5467 (near, te 8.5 m): fitness at truth 0.11, at answer 0.87; after (a) 0.13, (b) 0.86; moved (a) 0.78 m, (b) 0.14 m; apart 9.00 m / 1.81 deg
- Sejong02 5996 (near, te 7.5 m): fitness at truth 0.16, at answer 0.78; after (a) 0.23, (b) 0.79; moved (a) 1.81 m, (b) 0.03 m; apart 6.52 m / 0.47 deg

Five of the eight lie on one DCC02 stretch (frames 6,108-6,245) where the best fitness is only 0.53-0.56; in all eight the fitness after start (b) is higher than after start (a).

## 3. Offset per area (200 m cells of the true position, cells with at least 3 counted samples)

| Sequence | Cell (200 m) | Counted samples (near / found) | Agree share | Offset truth -> registration, mean x / y (m) | Length (m) | Spread (RMS, m) | Our error (answer - truth), mean x / y (m) | Residual of our answer, median (m) |
|---|---|---|---|---|---|---|---|---|
| DCC02 | -1,-1 | 6 (0 / 6) | 100% | 0.01 / 0.35 | 0.35 | 0.40 | -0.01 / 0.49 | 0.12 |
| DCC02 | -1,0 | 7 (0 / 7) | 100% | 0.49 / -0.70 | 0.85 | 0.57 | 0.47 / -0.70 | 0.11 |
| DCC02 | -1,1 | 19 (12 / 7) | 100% | -0.91 / -2.09 | 2.28 | 0.73 | -0.92 / -2.13 | 0.12 |
| DCC02 | 0,0 | 19 (12 / 7) | 100% | -1.58 / 0.71 | 1.73 | 0.74 | -1.60 / 0.71 | 0.06 |
| DCC02 | 0,1 | 20 (13 / 7) | 100% | -1.76 / -2.26 | 2.86 | 1.24 | -1.75 / -2.28 | 0.07 |
| DCC02 | 0,2 | 13 (13 / 0) | 100% | -2.43 / -3.08 | 3.93 | 0.37 | -2.42 / -3.07 | 0.07 |
| DCC02 | 1,0 | 13 (13 / 0) | 100% | -3.96 / 1.63 | 4.28 | 0.58 | -3.97 / 1.70 | 0.14 |
| DCC02 | 1,1 | 12 (12 / 0) | 92% | -4.74 / -0.83 | 4.81 | 1.17 | -4.72 / -0.89 | 0.07 |
| DCC02 | 2,0 | 12 (12 / 0) | 100% | -6.36 / 1.82 | 6.61 | 1.14 | -6.36 / 1.83 | 0.15 |
| DCC02 | 2,1 | 8 (8 / 0) | 67% | -6.32 / 0.30 | 6.33 | 0.38 | -6.34 / 0.29 | 0.07 |
| Riverside02 | 0,0 | 13 (11 / 2) | 100% | 1.21 / 1.68 | 2.07 | 0.38 | 1.23 / 1.63 | 0.17 |
| Riverside02 | 2,0 | 14 (12 / 2) | 100% | 3.02 / -3.59 | 4.69 | 1.67 | 3.04 / -3.55 | 0.11 |
| Riverside02 | 3,0 | 11 (11 / 0) | 100% | 2.69 / -3.88 | 4.72 | 0.38 | 2.62 / -3.89 | 0.13 |
| Riverside02 | 3,1 | 11 (11 / 0) | 100% | 4.31 / -6.98 | 8.20 | 2.29 | 4.30 / -6.94 | 0.09 |
| Riverside02 | 3,2 | 13 (11 / 2) | 100% | 1.39 / -1.81 | 2.28 | 0.21 | 1.41 / -1.78 | 0.06 |
| Riverside02 | 3,3 | 13 (11 / 2) | 100% | 1.24 / -1.75 | 2.14 | 0.26 | 1.24 / -1.75 | 0.04 |
| Riverside02 | 4,1 | 10 (10 / 0) | 91% | 6.69 / -9.37 | 11.51 | 0.57 | 6.68 / -9.34 | 0.06 |
| Riverside02 | 4,2 | 11 (11 / 0) | 100% | 3.82 / -5.57 | 6.75 | 1.27 | 3.79 / -5.60 | 0.05 |
| Riverside02 | 4,3 | 3 (0 / 3) | 100% | 0.21 / -0.39 | 0.44 | 0.30 | 0.22 / -0.42 | 0.06 |
| Riverside02 | 5,2 | 13 (11 / 2) | 100% | 1.80 / -2.65 | 3.20 | 1.32 | 1.78 / -2.63 | 0.07 |
| Sejong02 | -1,34 | 4 (4 / 0) | 100% | 1.02 / -1.64 | 1.93 | 0.05 | 1.00 / -1.69 | 0.09 |
| Sejong02 | -2,34 | 4 (4 / 0) | 100% | 0.87 / -2.03 | 2.21 | 0.23 | 0.88 / -2.04 | 0.06 |
| Sejong02 | -6,19 | 5 (4 / 1) | 100% | 2.19 / 0.23 | 2.20 | 1.06 | 2.22 / 0.21 | 0.08 |
| Sejong02 | -6,20 | 3 (3 / 0) | 75% | 6.18 / 0.19 | 6.18 | 2.01 | 6.19 / 0.17 | 0.06 |
| Sejong02 | -6,21 | 4 (4 / 0) | 100% | 6.94 / 0.65 | 6.97 | 2.42 | 6.94 / 0.63 | 0.06 |
| Sejong02 | -6,22 | 4 (4 / 0) | 100% | -1.71 / -2.04 | 2.66 | 0.43 | -1.71 / -2.00 | 0.10 |
| Sejong02 | -7,15 | 4 (4 / 0) | 100% | -2.20 / 1.10 | 2.46 | 0.40 | -2.15 / 1.06 | 0.13 |
| Sejong02 | -7,16 | 4 (4 / 0) | 100% | -2.72 / 1.22 | 2.98 | 0.32 | -2.74 / 1.18 | 0.08 |
| Sejong02 | -7,22 | 4 (4 / 0) | 100% | -5.91 / -2.98 | 6.62 | 0.80 | -5.91 / -2.97 | 0.06 |
| Sejong02 | -7,23 | 3 (3 / 0) | 75% | -5.94 / -2.35 | 6.39 | 1.16 | -5.93 / -2.35 | 0.05 |
| Sejong02 | -7,24 | 4 (4 / 0) | 100% | 5.82 / 0.39 | 5.84 | 2.07 | 5.81 / 0.40 | 0.07 |
| Sejong02 | -7,25 | 4 (4 / 0) | 100% | 5.48 / 0.70 | 5.52 | 0.40 | 5.47 / 0.66 | 0.12 |
| Sejong02 | -7,26 | 4 (4 / 0) | 100% | 4.20 / 0.24 | 4.21 | 0.62 | 4.22 / 0.21 | 0.07 |
| Sejong02 | -8,11 | 4 (4 / 0) | 100% | 3.29 / -0.13 | 3.29 | 0.75 | 3.29 / -0.14 | 0.06 |
| Sejong02 | -8,12 | 4 (4 / 0) | 100% | 4.87 / -0.37 | 4.89 | 0.75 | 4.87 / -0.38 | 0.09 |
| Sejong02 | -8,13 | 4 (4 / 0) | 100% | 4.48 / -0.59 | 4.52 | 0.96 | 4.46 / -0.61 | 0.06 |
| Sejong02 | 10,6 | 4 (4 / 0) | 100% | 0.93 / -0.71 | 1.17 | 3.48 | 0.93 / -0.70 | 0.04 |
| Sejong02 | 10,7 | 3 (3 / 0) | 100% | 4.38 / -4.51 | 6.29 | 0.02 | 4.40 / -4.47 | 0.06 |
| Sejong02 | 11,7 | 4 (4 / 0) | 100% | 3.56 / -3.38 | 4.91 | 0.84 | 3.55 / -3.35 | 0.05 |
| Sejong02 | 14,13 | 4 (4 / 0) | 100% | 1.93 / -1.63 | 2.53 | 0.08 | 1.98 / -1.58 | 0.12 |
| Sejong02 | 14,14 | 4 (4 / 0) | 100% | 1.71 / -1.69 | 2.40 | 0.02 | 1.76 / -1.56 | 0.13 |
| Sejong02 | 15,14 | 4 (3 / 1) | 100% | 1.43 / -1.30 | 1.94 | 0.38 | 1.43 / -1.28 | 0.07 |
| Sejong02 | 24,20 | 5 (4 / 1) | 100% | 2.10 / -0.22 | 2.11 | 0.50 | 2.06 / -0.22 | 0.08 |
| Sejong02 | 8,5 | 5 (4 / 1) | 100% | 1.03 / -2.11 | 2.35 | 0.84 | 1.07 / -2.08 | 0.06 |
| Sejong02 | 9,5 | 4 (4 / 0) | 100% | 1.52 / -3.48 | 3.80 | 1.11 | 1.55 / -3.45 | 0.09 |

| Sequence | Areas with 3+ counted samples | Offset length per area, min - max (m) | Spread within an area, median / max (m) |
|---|---|---|---|
| DCC02 | 10 | 0.3 - 6.6 | 0.66 / 1.24 |
| Riverside02 | 10 | 0.4 - 11.5 | 0.48 / 2.29 |
| Sejong02 | 25 | 1.2 - 7.0 | 0.75 / 3.48 |

The offset changes smoothly from area to area: predicting a sample's offset by the median of the other counted samples within 150 m (leave one out) (median / 90% error of the predicted offset, m): DCC02 0.54 / 1.00 (n 129), Riverside02 0.68 / 1.80 (n 132), Sejong02 0.63 / 2.36 (n 110). Our error (answer minus truth) equals the offset in every area within 0.1 m.

## 4. Every query with a near answer

| Sequence | Queries registered | Both starts agree | Fitness at truth / after registration (median) | Offset truth -> registration, median / 90% (m) | Registration nearer to the answer of start (b) than to the truth | Residual of that answer, median / 90% (m) |
|---|---|---|---|---|---|---|
| DCC02 | 2,147 | 2,078 (96.8%) | 0.18 / 0.87 | 4.55 / 6.59 | 2,078 | 0.10 / 0.25 |
| Riverside02 | 1,342 | 1,333 (99.3%) | 0.16 / 0.80 | 5.43 / 11.23 | 1,303 | 0.09 / 0.17 |
| Sejong02 | 2,499 | 2,285 (91.4%) | 0.16 / 0.84 | 4.08 / 7.62 | 2,161 | 0.08 / 0.32 |

| Sequence | Counted queries | True position to the nearest map pose, median (m) | Registered position to the nearest map pose, median (m) |
|---|---|---|---|
| DCC02 | 2,078 | 2.21 | 0.40 |
| Riverside02 | 1,333 | 2.90 | 3.10 |
| Sejong02 | 2,285 | 4.46 | 0.50 |

- 91-99% of the 5,988 queries give one pose from both starts. In every counted query of DCC02, 98% of Riverside02
  and 95% of Sejong02 the registered pose is nearer to the answer than to the truth (the rest are queries where
  start (b) came from a BEVPlace++ answer that is itself off).
- DCC02 and Sejong02: the registered query position lies on the map track (0.40 and 0.50 m to the nearest map pose),
  the truth 2.2 and 4.5 m beside it. The query drove the map lane; the truth puts it beside it. Riverside02: the query
  drove about 3 m from the map track (registered 3.1 m, truth 2.9 m), yet the truth is still 5.4 m (median) off the
  registered pose: on Riverside02 the query did drive another lane, but that does not explain the offset.

## 5. What the near answers become with the registered pose as truth

Sampled queries (section 2), the answer compared with the registered pose of that query:

| Method | Sequence | Sampled queries with a counted registration and an answer of the method | Class against the stored truth (found / near / wrong) | Class against the registered pose (found / near / wrong) |
|---|---|---|---|---|
| Ours, single scan | DCC02 | 129 | 34 / 95 / 0 | 129 / 0 / 0 |
| Ours, single scan | Riverside02 | 132 | 33 / 99 / 0 | 132 / 0 / 0 |
| Ours, single scan | Sejong02 | 131 | 33 / 98 / 0 | 131 / 0 / 0 |
| BEVPlace++ | DCC02 | 108 | 30 / 78 / 0 | 108 / 0 / 0 |
| BEVPlace++ | Riverside02 | 98 | 29 / 69 / 0 | 98 / 0 / 0 |
| BEVPlace++ | Sejong02 | 105 | 30 / 75 / 0 | 105 / 0 / 0 |
| Ours, accumulation | DCC02 | 126 | 33 / 93 / 0 | 126 / 0 / 0 |
| Ours, accumulation | Riverside02 | 114 | 30 / 84 / 0 | 113 / 1 / 0 |
| Ours, accumulation | Sejong02 | 123 | 36 / 87 / 0 | 123 / 0 / 0 |

All near answers (section 4), the answer compared with the registered pose of the same query:

| Method | Sequence | Near answers (stored truth) | With an agreeing registration | Against the registered pose: found / near / wrong | No agreeing registration |
|---|---|---|---|---|---|
| Ours, single scan | DCC02 | 2,126 | 2,057 | 2,057 / 0 / 0 | 69 |
| Ours, single scan | Riverside02 | 1,296 | 1,287 | 1,287 / 0 / 0 | 9 |
| Ours, single scan | Sejong02 | 1,942 | 1,806 | 1,806 / 0 / 0 | 136 |
| BEVPlace++ | DCC02 | 1,589 | 1,588 | 1,587 / 1 / 0 | 1 |
| BEVPlace++ | Riverside02 | 997 | 993 | 962 / 31 / 0 | 4 |
| BEVPlace++ | Sejong02 | 2,124 | 1,913 | 1,765 / 148 / 0 | 211 |
| Ours, accumulation | DCC02 | 2,247 | 1,976 | 1,973 / 3 / 0 | 271 |
| Ours, accumulation | Riverside02 | 1,241 | 1,201 | 1,198 / 3 / 0 | 40 |
| Ours, accumulation | Sejong02 | 2,107 | 1,742 | 1,742 / 0 / 0 | 365 |

- Ours, single scan: of 5,364 near answers, 5,150 have an agreeing registration, and **all 5,150 are found** against
  it (within 2 m and 5 deg); 214 have none (no verdict). No near answer of ours stays off.
- BEVPlace++: of 4,710 near answers, 4,494 have an agreeing registration; 4,314 become found and 180 stay near (31 on
  Riverside02, 148 on Sejong02, 1 on DCC02); 216 have none.
- Ours, accumulation: 4,919 of 5,595 near answers counted; 4,913 become found, 6 stay near.
- The found answers of the control sample stay found (100 of 100). Found answers outside the sample were not
  registered; the control sample and the offsets below 2 m under them (section 2) make a change of class unlikely
  but this is not measured.

## 6. Verdict per sequence

- **DCC02: reading (1).** The truths of DCC01 and DCC02 are offset locally by 0.3-6.6 m (per area; spread within an
  area 0.4-1.2 m). The query drove the map lane. All 2,057 counted near answers of ours are found against the
  registration.
- **Riverside02: reading (1).** Offset 0.4-11.5 m per area (spread up to 2.3 m). The query did drive about 3 m beside
  the map track in places, but the registration still places it at our answer, not at the truth. All 1,287 counted
  near answers of ours are found against the registration.
- **Sejong02: reading (1).** Offset 1.2-7.0 m per area, almost all across the road (spread up to 3.5 m). The query
  drove the map lane. All 1,806 counted near answers of ours are found against the registration.
- With the registered pose as truth, ours (single scan) has 0 near answers among the 5,150 counted; with the stored
  truth the near count is an error of the truth, not of the method. The same holds for most of BEVPlace++'s near
  answers (4,314 of 4,494).

## 7. Limits

- The registration says that the two sessions' truths disagree; it does not say which session is off. Both readings
  of the original question are about the query truth relative to the map truth, and only that relative offset
  matters for the evaluation.
- GICP can converge to a wrong pose in a repeated scene. Counted are only queries where both starts agree; the
  fitness after registration (median 0.81-0.85) equals that of found answers.
- One map scan per query (the nearest to the answer). A map scan nearest to the truth was not tried.
- Rotation: the registered rotation replaces the truth rotation in sections 4-5; the near answers are not turned
  (median offset of heading below 1 deg).
