# Landmarks and landmark attributes that survive drone to satellite (agent "features", night 2026-11-23)

Brief: `data/work/demos/_status/brief_features.md`; rules: `data/work/demos/_status/agent_rules_v4.md`. Progress:
`data/work/demos/_status/features.md`. Run ids `ft-*` (per-query files in `data/work/demos/aerial/results/`).
Earlier state: `docs/aerial_satellite.md` sections 15-19. All choices on the tune part (204 queries); no report run.

Found = within 10 m and 5 deg of the truth; wrong place = answered more than 50 m away. "First" = the best group of
the engine is the true pose (answered or not). Counts in the tables are counts of queries.

## A. Edge direction of the Harris corners

### A.1 Which direction survives the change of view (tune, truth side, r = 3 m)

Every Harris corner (0.5 m, 5,000 per km2: the frozen points, unchanged; checked: 50 of 50 drone files and 99 of
99 satellite chunks give the same points) gets an edge direction from the grey image at 0.25 m per pixel
(`aerial/detectors.orientations`, `corners(orient=...)`): gradients after a Gaussian of 0.5 m, then

- `o2`: the structure tensor (doubled angle), the edge direction modulo 180 deg;
- `o4`: the same with the quadrupled angle, modulo 90 deg: the two edges of a right-angle corner give the same value;
- `oh`: the peak of the magnitude-weighted gradient-orientation histogram (36 bins), modulo 180 deg.

Test (`scripts/aerial/dir_study.py`, `diag/dir_study.json`; tune, 204 drone images against the flight-area map from
zoom 19, truth side): a drone corner found again within 3 m keeps the match if a map corner within 3 m agrees in
direction after the drone direction is turned by the true heading. Chance: the same at random poses (random
heading). Found again 0.486, chance 0.140 without the test.

| Field, window | Error of the nearest pair (median) | True kept at 7.5 / 10 / 15 deg | Chance kept at 7.5 / 10 / 15 deg |
|---|---|---|---|
| o2, 2 m | 26.3 deg | - / 0.27 / 0.37 | - / 0.12 / 0.18 |
| oh, 2 m | 14.1 deg | - / 0.47 / 0.52 | - / 0.12 / 0.18 |
| oh, 6 m | 3.2 deg | 0.62 / 0.64 / 0.66 | 0.08 / 0.11 / 0.17 |
| o4, 1 m | 9.5 deg | - / 0.54 / 0.68 | - / 0.23 / 0.35 |
| o4, 2 m | 5.6 deg | - / 0.70 / 0.80 | - / 0.23 / 0.35 |
| o4, 3 m | 4.0 deg | - / 0.80 / 0.88 | - / 0.23 / 0.34 |
| **o4, 4 m** | 3.2 deg | 0.79 / **0.86** / 0.93 | 0.17 / **0.23** / 0.34 |
| o4, 6 m | 2.3 deg | 0.89 / 0.93 / 0.97 | 0.16 / 0.22 / 0.34 |

- A direction modulo 180 deg loses a third to a half of the true matches: at a corner the two edges are close in
  strength and the stronger one changes between the views (oh: the error is either below 5 deg or near 90 deg).
- **Modulo 90 deg (o4) survives**: with a 4 m window 86% of the true matches agree within 10 deg, against 23% of
  the chance matches (the uniform rate is 20 / 90 = 22%). Larger windows agree better (6 m: 93%), but the
  direction then describes the area (the street grid) more than the corner.
- Chosen for the engine: o4, window 4 m (`harris05_d5k_ow4`, variant `d_harris05_d5k_ow4_z19`), tolerance 10 deg;
  the 6 m window (`harris05_d5k_ow6`) is kept as the second choice. Cost: 22 ms per drone image (Harris alone 4 ms;
  the histogram loop in Python is most of it), 2.8 s per km2 of map on one core.

### A.2 The direction in the engine (options, off by default)

One direction per landmark (radians, NaN = none) and a period (90 deg here, 180 deg for a line). Both uses are
options that are off by default:

- **Candidate test** (`extra['dir_filter_deg']`; `gpu/cuda/scale.cu` kernel `s2_dir`, `kernels_scale.dir_filter`,
  `TripleBackend.set_directions`, compact pipeline only): after the lookup, before the cap and the fit, a candidate
  (query triple, map triple) is kept only if its three direction pairs agree within the tolerance under the heading
  of its own triple fit. The twin bits (an earlier ordering of the same query triple with the same map triple) of
  orderings that fail are cleared, so the kept list is the one a lookup with the test would give. With the test on,
  the lookup returns all candidates (no cap), the test removes most, and the cap applies to the rest.
- **Count test** (`extra['dir_count_deg']`; `aerial/tri_gpu.DirCount`): the count of each group is recomputed on the
  host at the pooled pose (as the backend counts: each query landmark takes its nearest map landmark within the count
  radius, each map landmark keeps its closest query landmark), and a pair counts only if the directions agree under
  the group's heading. The chance rate of the bound is multiplied by 2 x tolerance / period (a random heading), and
  the local term counts the shifted poses with the same test. Check: with the test off (`extra['recount']`) the host
  count equals the backend count in all but 1 group of 40 tune queries (a float32 boundary; `ft-test-rc`).
- Map directions: `run.py --map-dir <detector>` reads the directions of a detector with the same points
  (`satmap.map_dirs` checks that the points are equal); query directions: `queries.frame_dirs`, and for strips turned
  by the image motion (`strip_points(with_dir=True)`; the direction of the strongest member of a merged cluster).

**For LiDAR** the same two options apply unchanged: a landmark's horizontal direction (the direction of a wall edge,
the normal of a vertical plane, the main axis of a pole cluster's footprint) modulo 180 deg (90 deg for building
corners), NaN for round objects (trees, poles); the heading comes from the 4-DoF fit with gravity as here.

**Into the lookup key** (not built): three more descriptor numbers per triple, the direction of each corner relative
to the side AB (invariant to the heading), modulo 90 deg; the grid then holds 5 + 3 numbers, the three angles
periodic, with the tolerance as cell size. The test would then remove the failing candidates before they are
enumerated, which is what makes the 2,460 km2 map fit (see A.3: the test keeps 3-4% of the candidates).

### A.3 Results on tune (M1)

Runs `ft-tune-<map>-<config>-s<0|3>` (`scripts/aerial/ft_runs.sh`, `ft_m1.sh`; table `scripts/aerial/ft_table.py`).
CUDA triples with the frozen values (count radius 2 m, ratio 1.5, eps 0.01), cap 64 million; configs in
`configs/aerial/ft/`: `c64` (no direction), `c64_f10` (candidate test 10 deg), `c64_n10` (count test 10 deg),
`c64_f10n10` (both), `_h15` (lookup tolerance 1.5 m instead of 2 m). The map is the frozen one
(`big_d_harris05_d5k_z19`; flight area `sat_d_harris05_d5k_z19`), with the directions of `harris05_d5k_ow4`.
"True" / "wrong" count: the count of the group at the true pose and the best count of a group more than 50 m away,
medians over the queries that have such a group (with the test when it is on; "geo" = without).

| Map | Config | Single images: found (first) | Strips: found (first) | Wrong place | Candidates per query (after the test) | True / wrong count (geo), single |
|---|---|---|---|---|---|---|
| 1.27 km2 | c64 | 77 (122) | 78 (110) | 0 | 0.47M | 29 / 17 |
| 1.27 km2 | c64_f10 | 98 (137) | 91 (122) | 0 | 0.034M | 27 / 15 |
| 1.27 km2 | c64_n10 | 95 (127) | 83 (112) | 0 | 0.47M | 25 / 8 (29 / 17) |
| 1.27 km2 | **c64_f10n10** | **98** (139) | **89** (122) | 0 | 0.034M | 25 / 13 (27 / 15) |
| 1.27 km2 | c64_h15 / c64_h15_f10n10 | 76 / 92 | 66 / 69 | 0 | 0.21M / 0.015M | |
| 25 km2 | c64 | 65 (93) | 67 (78) | 0 | 9.2M | 32 / 18 |
| 25 km2 | **c64_f10n10** | **91** (125) | **81** (102) | 0 | 0.32M | 26 / 13 (29 / 16) |
| 25 km2 | c64_h15 / c64_h15_f10n10 | 66 / 88 | 50 / 63 | 0 | 4.0M / 0.14M | |
| 100 km2 | c64 | 56 (82) | 52 (62) | 0 | 35.7M | 34 / 18 |
| 100 km2 | c64_f10 | 74 (117) | 77 (95) | 0 | 1.0M | 29 / 16 |
| 100 km2 | c64_n10 | 73 (83) | 59 (62) | 0 | 35.7M | 29 / 7 (34 / 18) |
| 100 km2 | **c64_f10n10** | **89** (118) | **78** (95) | 0 | 1.0M | 26 / 12 (29 / 16) |
| 100 km2 | c64_h15 / c64_h15_f10n10 | 56 / 81 | 46 / 54 | 0 | 15.5M / 0.44M | |
A3_625

- **The direction raises found at every map size, with no wrong place**: single images 77 / 65 / 56 -> 98 / 91 / 89
  at 1.27 / 25 / 100 km2; strips 78 / 67 / 52 -> 89 / 81 / 78. The found count hardly falls with the map size any
  more up to 100 km2.
- **The candidate test removes 97% of the candidates** (100 km2: 35.7 million -> 1.0 million per query, under any
  cap), and the true group comes first far more often (82 -> 118 at 100 km2).
- **The count test lowers the best wrong count**: 18 -> 12 at 100 km2 (with the candidate test; 7 with the count
  test alone, whose groups are chosen without the direction), while the true group keeps 26 of 29.
- The lookup tolerance 1.5 m is worse than 2 m with the direction (it halves the candidates, but the direction
  test removes far more).
- Engine time (median, under load): 100 km2 0.20 s without, 0.23 s with the direction (the test enumerates and
  fits every candidate once; in the lookup key it would cost nothing, A.2).

**Margin of the count (oracle, tune, 100 km2, single images; `scripts/aerial/ft_oracle_count.py`,
`ft_hyp_recount.py`, `diag/ft_oracle_*.csv`, `diag/ft_hyp_*.csv`).** "True" = the count at the true pose from the
truth (no refit); "wrong" = the best count of the pieces agent's verified hypotheses more than 50 m away (512 vote
bins verified, the best 100 kept per query: `results/pc-hyp-pc-tune-B5km-single-g512-s0.npz`), recounted with each
rule; or the best of 512 random poses.

| Count rule | True (median) | Best wrong of the verified hypotheses | true > wrong | true >= 1.5 x wrong | true >= 1.5 x best of 512 random poses |
|---|---|---|---|---|---|
| radius 2 m (now) | 21 | 24 | 63 | 14 | 92 |
| 2 m, direction 10 deg | 18 | 12 | 143 | 96 | 166 |
| 2 m, direction 5 deg | 14 | 8 | 155 | 120 | 171 |
| 1.5 m | 14 | 19 | 43 | 10 | 86 |
| 1.5 m, direction 10 deg | 13 | 10 | 120 | 74 | 158 |
| 1.5 m, direction 5 deg | 10 | 7 | 134 | 100 | 161 |
| 1 m, direction 10 deg | 6 | 7 | 86 | 44 | 133 |
| distance weight 2 m | 12.3 | 15.8 | 59 | 13 | 93 |
| distance weight 2 m, direction 10 deg | 10.9 | 8.4 | 132 | 69 | 160 |
| 2.5 m, direction 5 deg | 17.5 | 9 | 172 | 128 | |
| **3 m, direction 5 deg** | 20.5 | 10 | **186** | **142** | |
| 3 m, direction 7.5 deg | 23.5 | 13 | 180 | 127 | |
| 6 m window: 2 m, direction 5 deg | 16 | 10 | 153 | 125 | |
| 6 m window: 3 m, direction 5 deg | 23 | 12 | 177 | 138 | |

Likelihood-ratio score against the 5 deg count, the same hypotheses, the 102 odd-numbered queries (histograms fitted on
the 102 even-numbered ones; `scripts/aerial/ft_lr_score.py`, `diag/ft_lr_pc-tune-B5km-single-g512-s0.csv`):

| Score | True (median) | Best wrong (median) | true > wrong | true >= 1.5 x wrong |
|---|---|---|---|---|
| likelihood ratio (0.5 m x 2.5 deg bins, positive terms) | 80.5 | 46.3 | 90 of 102 | 64 of 102 |
| count, 2 m, direction 5 deg | 14 | 8 | 79 of 102 | 58 of 102 |

- The direction in the count is the lever: with the plain 2 m count the best verified wrong group counts more than
  the true pose in two thirds of the queries; with 5 deg the true pose leads in 155 of 204.
- A smaller radius and the distance weight do not help (the true count falls as much as the wrong one). With the
  5 deg test a WIDER radius helps: 3 m separates 186 of 204 (true >= 1.5 x wrong in 142); the direction removes
  the chance pairs that a wide radius would let in. Caveat: the true pose here is the truth without a refit (its error
  of about 1 m favours a wide radius), and the hypotheses were chosen by the plain count; the engine runs decide.
- The 6 m window raises the true count and the wrong count alike (3 m, 5 deg: 23 / 12 against 20.5 / 10): no gain.
- A likelihood-ratio score (sum of the positive log ratios of p_true / p_chance in 2D histograms of distance and
  direction difference, fitted on the even-numbered queries, measured on the odd ones, 102 queries): true > wrong in
  90 against 79 for the 5 deg count, true >= 1.5 x wrong in 64 against 58 (`ft_lr_score.py`). It needs another
  decision bound (the binomial NFA counts matches), so it stays a check.

### A.4 The frozen variant (tune, 2026-11-23 20:40)

**Frozen:** map points `big_d_harris05_d5k_z19` (unchanged), map directions `harris05_d5k_ow4` (o4, window 4 m),
query variant `d_harris05_d5k_ow4_z19`, config `configs/aerial/ft/c64_f10n10.toml` (candidate test 10 deg, count
test 10 deg, period 90 deg, count radius 2 m, the other values frozen in part 3; cap 64 M for the single map).

The oracle margin favoured a 5 deg count test and a 3 m radius; the engine does not confirm it (tune, single images /
strips, 0 wrong place in every run):

| Config | 1.27 km2 | 25 km2 | 100 km2 |
|---|---|---|---|
| count test 10 deg, 2 m (frozen) | 98 / 89 | 91 / 81 | 89 / 78 |
| count test 5 deg, 2 m | 83 / 86 | 83 / 76 | 80 / 76 |
| count test 5 deg, 2.5 m | 80 / 81 | 81 / 73 | 81 / 72 |
| count test 5 deg, 3 m | 67 / 74 | 67 / 72 | 66 / 71 |
| count test 5 deg, 3 m, window 6 m | 83 / 83 | 76 / 79 | 75 / 75 |

Measured reason (1.27 km2, single images): of the 54 queries whose true group is first but not answered with the
5 deg test, 52 fail the bound (log10 NFA above -2) and 19 the ratio rule (frozen 10 deg: 41 such queries, 32 and 25).
The local term of the bound counts the same query at poses shifted by 6-18 m with the same heading; those keep their
direction agreement, while the tighter test lowers the true count, so the binomial tail of the local term weakens.

## B. Other key points

### B.1 Learned detectors (detectors only; no descriptor is used)

`scripts/aerial/kp_learned.py` in the separate environment `data/work/envs/kpts` (torch 2.15, kornia 0.9.2; weights
downloaded by kornia from the projects' public releases: DeDoDe and DeDoDe v2 MIT, DISK Apache-2.0, ALIKED
BSD-3-Clause, XFeat Apache-2.0). The same drone images and satellite chunks as Harris (`cache/img025`), given to the
network at 0.5 or 0.25 m per pixel; then the same selection as Harris: inside the valid area, radius NMS 3 m, the
strongest 5,000 per km2. Found again and chance as in `docs/aerial_satellite.md` section 15 (`diag.py`, tune, 3 m;
`diag/sat_d_<det>_tune_r3_h650.csv`). Time: GPU, under load (RTX 5090).

| Detector | Input | Map per km2 | Found again | Chance | Drone ms / image | Map s / km2 | GPU MB |
|---|---|---|---|---|---|---|---|
| **Harris 0.5 m (the bar)** | grey, 0.5 m | 4,807 | **0.481** | **0.147** | 4.3 (CPU) | 0.54 (CPU) | 0 |
| Harris 0.5 m with o4 direction | grey | 4,807 | 0.481 | 0.147 | 22 (CPU) | 2.8 (CPU) | 0 |
| DeDoDe v2 (L-C4-v2) | 0.5 m / 0.25 m | 4,959 / 5,029 | 0.232 / 0.192 | 0.134 / 0.140 | 9.4 / 20.1 | 0.96 / 2.4 | 290 / 825 |
| DeDoDe (L-upright) | 0.5 m / 0.25 m | 4,755 / 4,620 | 0.208 / 0.196 | 0.135 / 0.127 | 10.3 / 25.6 | 1.13 / 2.8 | 290 / 825 |
| ALIKED (n16) | 0.5 m / 0.25 m | 5,932 / 5,766 | 0.260 / 0.216 | 0.171 / 0.161 | 6.3 / 8.9 | 0.67 / 1.08 | 159 / 629 |
| DISK (depth) | 0.5 m / 0.25 m | 6,882 / 6,246 | 0.265 / 0.244 | 0.238 / 0.195 | 7.4 / 13.7 | 0.74 / 1.85 | 247 / 968 |
| XFeat | 0.5 m / 0.25 m | 6,244 / 6,108 | 0.230 / 0.289 | 0.178 / 0.177 | 12.9 / 12.2 | 1.02 / 0.75 | 18 / 38 |

- **Every learned detector is far below the bar**: found again 0.19-0.29 against Harris 0.48 at about the same
  density, chance 0.13-0.24 (Harris 0.15). They were stopped here (no engine run). The same held for SuperPoint,
  ALIKED and DISK at 0.5 m in part 2 (0.16-0.28). Probable reason (not measured): these networks are trained on
  ground photographs of one scene under a change of view, while here the two images differ in sensor, date, season
  and light.
- The map density of the learned detectors is 4,600-6,900 per km2 (the cap counts the valid area of a chunk
  window, as for Harris; the score order and NMS leave more points in the chunk cores).

B_REST

## C. The best combination at scale

PLACEHOLDER_C

## D. Plots

`scripts/aerial/ft_plots.py`, `data/work/demos/aerial/fig/night/` (plain, 150 dpi):

- `found_again_vs_chance.png`: found-again share against chance share per detector (tune, 3 m, truth side; one
  point per detector; the diagonal is chance level). Harris corners lie highest above the diagonal; every learned
  detector lies close to it.
- `candidates_found_vs_area.png`: candidates per query (after the direction test) and found on tune against the map
  area, with and without the edge directions (cap 64 M, lookup tolerance 2 m).

## Commands

PLACEHOLDER_CMD
