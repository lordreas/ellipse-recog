# Landmarks and landmark attributes that survive drone to satellite (agent "features", night 2026-11-23)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Brief: `data/work/demos/_status/brief_features.md`; rules: `data/work/demos/_status/agent_rules_v4.md`. Progress:
`data/work/demos/_status/features.md`. Run ids `ft-*` (per-query files in `data/work/demos/aerial/results/`).
Earlier state: `docs/aerial_satellite.md` sections 15-19. All choices on the tune part (204 queries); no report run.

Found = within 10 m and 5 deg of the truth; wrong place = answered more than 50 m away. "First" = the best group of
the engine is the true pose (answered or not). Counts in the tables are counts of queries.

**Result of the night (tune part only).** An edge direction per Harris corner (structure tensor with the quadrupled
angle, modulo 90 deg, 4 m window) survives drone to satellite (86% of the true matches agree within 10 deg against
23% of the chance matches). Used as a candidate test and in the count (10 deg) it raises found on tune from 77 / 65 /
56 / 25 to 98 / 91 / 89 / 72 single images at 1.27 / 25 / 100 / 625 km2 (cap 64 M), with no wrong place, and the test
keeps 3% of the candidates. A denser corner set used only in the count (12,000 per km2 with directions) adds 6-15
single images (113 / 105 / 102 / 78), still with no wrong place and no not-in-map answer; a query cap of 4,096 triples
lifts the strips of 7 above the single images (25 km2: 112 against 84; 625 km2: 85 against 61, single images 78).
A lookup tolerance of 2.5 m (single images) / 3 m (strips) adds more at 25 / 100 km2 (113 / 108 single images, 124 /
121 strips; not run at 625 km2), still with no wrong place and no not-in-map answer. Learned detectors (DeDoDe, ALIKED, DISK, XFeat),
a local corner selection, mixed line landmarks and second corner attributes do not beat the Harris corners with the
direction. Sections: A direction, B other key points, C at scale, E failure analysis and front-end checks, F the
direction in the lookup key (design note), D plots, G the options with their defaults, use for LiDAR and cost.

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
| 625 km2 | c64 (cap 64M, earlier runs `aerial-tune-B12.5km-tri-cap64m-s*`) | 25 (28) | 23 (23) | 0 | 214M (cap cuts all) | |
| 625 km2 | c64_h15 (`aerial-tune-B12.5km-tri-cap64m_h15-s*`) | 43 (47) | 32 (33) | 0 | 93M (cap cuts all) | |
| 625 km2 | **c64_f10n10** | **72** (91) | **59** (67) | 0 | 6.5M | 28 / 14 (31.5 / 16) |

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

**The bound stays as frozen** (tune, flight area, `scripts/aerial/ft_decision.sh`; not-in-map = the map per query
without the landmarks within 150 m of the query's images; single images / strips):

| Config | Found | Wrong place | Not-in-map answered (of 204) |
|---|---|---|---|
| frozen c64_f10n10 (eps 0.01, local term on) | 98 / 89 | 0 / 0 | 0 / 0 |
| eps 0.1 | 111 / 100 | 0 / 1 | 2 / 0 |
| without the local term | 114 / 109 | 0 / 1 | 5 / 5 |
| count test 5 deg, without the local term | 118 / 116 | 4 / 4 | 19 / 17 |

A looser bound answers more right places but also wrong ones and not-in-map queries: the local term and eps 0.01
stay. The refusals of A.4 are the price of the safety of the bound.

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

### B.2 A second attribute on the same Harris points

`aerial/detectors.orientations` (detector `harris05_d5k_ow4a`), `scripts/aerial/attr2_study.py`,
`diag/attr2_study.json`: tune, truth side, the nearest map corner within 3 m at the true pose (true) and at random
poses (chance); 7,040 true and 10,176 chance pairs.

| Attribute | True kept | Chance kept |
|---|---|---|
| direction o4, 10 deg (reference) | 0.86 | 0.23 |
| polarity: centre brighter or darker than its surround (difference of Gaussians, 1 m and 3 m) | 0.68 | 0.49 |
| polarity of the object quadrant (the o4 axes split a 4 m window; the quadrant that differs most) | 0.62 | 0.49 |
| bisector of the object quadrant, modulo 360 deg, within 20 deg | 0.46 | 0.11 |
| corner-strength rank among the corners within 30 m, within 0.25 | 0.49 | 0.41 |
| direction 10 deg + polarity | 0.58 | 0.11 |
| direction 10 deg + bisector | 0.42 | 0.06 |
| direction alone at 5 deg | 0.67 | 0.11 |
| direction alone at 2.5 deg | 0.43 | 0.06 |

- Polarity is independent of the direction (with it the chance share halves, 0.23 -> 0.11) but loses a third of the
  true matches; a direction test of 5 deg reaches the same chance share and keeps more (0.67 against 0.58).
- The bisector of the object quadrant adds the same as tightening the direction to 2.5 deg; the strength rank does not
  survive the change of view.
- No second attribute is kept: none beats a tighter direction test, and the engine already prefers the 10 deg count
  to the 5 deg one (A.4).

### B.3 Object corners with two edge directions (roof polygons)

`scripts/aerial/roofcorner_study.py` (tune, truth side, flight area): the roof-polygon vertices of part 2 (SAM
segments with a CLIP roof class, variant `cor_roofc`: 112 per drone image, 2,104 in the map) with the directions of
their two polygon edges (modulo 180 deg each); kept = a map corner within 3 m whose two edges agree with the drone
corner's two edges (either pairing) after the true heading.

| | Found again | Both edges within 10 deg | Both within 15 deg | One edge within 10 deg |
|---|---|---|---|---|
| true pose | 0.273 | 0.25 of them | 0.35 | 0.77 |
| random poses | 0.091 | 0.05 | 0.10 | 0.44 |
| Harris + o4 (reference) | 0.486 / chance 0.140 | o4 within 10 deg: 0.86 / chance 0.23 | | |

- The polygon edges of the same roof differ between the views (the simplified outline of a SAM mask): both edges
  agree for only a quarter of the true matches. The roof corners stay below the Harris corners with o4, and SAM on
  the map would take about 1 s per chunk on the GPU (part 2: 93 s for 99 chunks), about 45 h for the 171,810 chunks
  of the 2,460 km2 box. Not kept.

### B.4 Not done

- Road junctions from a road mask (no road mask that survives the change of view: the CLIP road class repeats at 0,
  `docs/aerial_satellite.md` section 15); LSD junctions were measured as a mixed landmark type (section E).


## C. The best combination at scale

**M3: found on tune by map size, the frozen variant against Harris without the direction** (single images /
strips, 0 wrong place in every row):

| Map | Harris, frozen cap 4M | Harris, cap 64M | Harris + o4 direction (frozen variant `c64_f10n10`) |
|---|---|---|---|
| 1.27 km2 | 77 / 78 | 77 / 78 | 98 / 89 |
| 25 km2 | 61 / 46 | 65 / 67 | 91 / 81 |
| 100 km2 | 20 / 15 | 56 / 52 | 89 / 78 |
| 625 km2 | 0 / 0 | 25 / 23 | 72 / 59 |
| 2,460 km2 | | | the pieces agent's runs |

**Final table of the night: found on tune by map size, each step added to the one before** (single images /
strips of 7; tune, 204 queries; single map, cap 64 M; 0 wrong place in every cell; not-in-map test 0 of 204
answered for the direction variant, the dense count set, the strips with the cap of 4,096 and both tolerances):

| Map | Harris, cap 64 M | + o4 direction (test and count, 10 deg) | + dense count set (12,000 per km2) | + query cap 4,096 for the strips | + lookup tolerance 2.5 m single / 3 m strips |
|---|---|---|---|---|---|
| 1.27 km2 | 77 / 78 | 98 / 89 | 113 / 93 | not run | not run |
| 25 km2 | 65 / 67 | 91 / 81 | 105 / 84 | 105 / 112 | 113 / 124 |
| 100 km2 | 56 / 52 | 89 / 78 | 102 / 84 | 102 / 105 | 108 / 121 |
| 625 km2 | 25 / 23 | 72 / 59 | 78 / 61 | 78 / 85 | not run |

Candidates per single query after the direction test (before it): 25 km2 0.32 M (9.2 M), 100 km2 1.0 M (36 M),
625 km2 6.5 M (214 M); with the tolerance 2.5 m 0.62 M (17 M) and 1.9 M (68 M).

With the dense count set (section E: 12,000 corners per km2 with o4 directions, used only in the count; option
`count_x`, `run.py --count-variant d_harris05_d12k_ow4_z19`), tune, 0 wrong place in every row:

| Map | Frozen variant | + dense count set | True group first (unchanged) |
|---|---|---|---|
| 1.27 km2 | 98 / 89 | 113 / 93 | 139-142 / 122 |
| 25 km2 | 91 / 81 | 105 / 84 | 125-126 / 102 |
| 100 km2 | 89 / 78 | 102 / 84 | 118 / 95 |
| 625 km2 | 72 / 59 | 78 / 61 | 91 / 67 |

The count set changes only the decision (the true group comes first as often as before); it answers 13-15 more
single images (6 at 625 km2). Strip length (25 km2, with the count set): single image 105, strip of 3 images 100,
of 5 91, of 7 84 (true group first 126 / 125 / 119 / 102): with the direction, longer strips lost. A first guess,
the image motion that joins the strip, is NOT the cause: an ORACLE strip joined with the true relative poses of its images (`run.py --strip-oracle`, diagnosis only)
finds less (strip of 3: 87, strip of 7: 76; true group first 112 / 84). The cause is the query cap of 1,024
triples: with 4,096 (`configs/aerial/ft/c64_q4k_f10n10.toml`) the strip of 7 finds 112 (true group first 131,
0 wrong), above the single image (105; with the cap of 4,096 the single image gives 103: the cap hardly binds for
72 landmarks). Engine time of the strip 114 ms against 71 ms (25 km2, under load). At 100 km2 the strip of 7 with
the cap of 4,096 finds 105 (cap 1,024: 84; single image 102), 0 wrong, 0.33 s per query (97 million candidates before
the direction test, 3.1 million after); not-in-map test (1.27 km2, strips, cap 4,096): 0 of 204 answered.
At 625 km2 the strip of 7 with the cap of 4,096 finds 85 (cap 1,024: 61; single image 78), true group first 96,
0 wrong place (`ft-tune-B12.5km-c64_q4k_f10n10_cd12k-s3`): 574 million candidates per query before the direction
test, 19.3 million after it; the lookup runs in pieces of 128 query triples (option `dir_chunk`, the same kept
list as one pass, test in `tests/test_aerial.py`) to stay under the 8 GB GPU limit; GPU peak 5.7 GB, host peak
7.1 GB, 6.7 s per query under load (the single image: 0.81 s).

At 625 km2 the direction test keeps 6.5 million of 214 million candidates per query (3%), so the 64 M cap cuts no
query; 0.93 s per query under load, host peak 4.7 GB. At 2,460 km2 a query makes about 840 million candidates
before the test (6.7 GB of 8-byte keys: more than one pass of the single map holds) and about 25 million after it.

**Map directions over the 2,460 km2 box** (`scripts/aerial/ft_dir_frontend.sh`, `ft_dir_shards.sh`; the frozen
points, detector `harris05_d5k_ow4`): chunk files `data/work/demos/aerial/cache/bigmap/harris05_d5k_ow4/<i>_<j>.npz`
(fields `x` ENU before the georeference shift, `dir1` = o4 in radians modulo pi/2, plus the other orientation fields),
the same points in the same order as `cache/bigmap/harris05_d5k/<i>_<j>.npz` except one chunk at +-12.5 km
(75 against 74 points), and over the whole +-24.8 km box 70 of 171,810 chunks differ by 1-3 points
(`scripts/aerial/ft_cmp_chunks.py`; probably tiles fetched again by the download after the frozen front-end ran):
`satmap.map_dirs` aligns by position (1 mm); a point without a partner gets no direction (NaN: no test). Read with
`satmap.map_dirs('big_d_harris05_d5k_z19', half_m, 'harris05_d5k_ow4')` or `run.py --map-dir harris05_d5k_ow4`.
Extraction: 171,810 chunks (the whole +-24.8 km box), complete on 2026-11-23 at 21:23; about 400 km2/h per core
(tile decode, Harris, orientation; under load), 6 jobs of one core and less than 3 GB each, about 55 min for the box;
1.7 GB on disk.

## E. Why a quarter of the queries never reach the list (625 km2, ORACLE)

The pieces agent's runs with the frozen direction variant at 625 km2 keep the best 100 verified hypotheses per query
(`results/pc-hyp-pc-tune-B12.5km-P5-dir-g512-s{0,3}.npz`); "in the list" = one within 10 m and 5 deg of the truth.
`scripts/aerial/ft_fail.py` (`diag/ft_fail_pc-tune-B12.5km-P5-dir-g512-s{0,3}.csv`): for each query the corners, the
count at the true pose from the truth (2 m, without and with the 10 deg direction test), the share of vegetation
(excess green) and the mean gradient of the drone image, and a cause.

| | Single images | Strips of 7 |
|---|---|---|
| in the list | 151 | 143 |
| not in the list | 53 | 61 |
| A: fewer than 12 found again at the true pose | 18 (median 10 found again of 58 corners) | 0 |
| B: found again, but the direction keeps less than 60% | 0 | 1 |
| C: found again and in direction, the vote misses | 35 (median 14 found again, 12 with direction, of 69) | 60 (27 / 22.5 of 132) |
| in the list, for comparison | 23 found again, 20 with direction, of 74 | 39 / 35 of 141 |

- **The direction is not the problem** (1 query of 114): the misses have FEWER corners found again: the share found
  again at the true pose is 0.20 against 0.33 in the list (single images; strips 0.20 against 0.28), and that share
  predicts the list best (correlation 0.53; vegetation share -0.14, mean gradient none).
- **The misses cluster along the flight**: frames 616-1241, 6066-6741 and from 10266 on (single images in the list
  44-46% there, 85-100% elsewhere); their found-again share is 0.20-0.26 against 0.28-0.39.
- The images (`fig/night/fail_*.png`: drone image and the satellite crop of the true place, corners drawn; frames
  10466 and 12141, single images; 6116 and 12891, strips) show village parts with houses, trees and gardens like the
  found ones. What differs: many drone corners lie next to, not on, a map corner, and the map has few corners on some
  houses: both sides keep only their strongest 5,000 per km2, and in a dense village the strongest sets of the two
  views overlap less.
- Cause C is mostly A seen through the vote: with 14 of 69 found again, the true place collects about as many
  agreeing triples as a chance place at 625 km2 (best wrong count 14-16).

**Front-end changes for these queries** (look ahead; tune; the frozen map files are not touched; found single
images / strips, 0 wrong place in every run; `scripts/aerial/ft_front.sh`, `ft_front2.sh`, `ft_local.sh`):

| Change | 1.27 km2 | 25 km2 |
|---|---|---|
| frozen variant (c64_f10n10) | 98 / 89 | 91 / 81 |
| more corners on the query side, in the triples: 8,000 per km2 | 78 / 77 | 70 / 64 |
| more corners on the query side, in the triples: 12,000 per km2 | 44 / 44 | |
| second landmark type mixed in (map and query): LSD junctions | 72 / 37 | 50 / 28 |
| second landmark type mixed in: LSD long-line mid points | 70 / 69 | 69 / 66 |
| denser corners in the COUNT only, query side only (12,000 per km2 against the 5,000 map) | 93 / - | |
| **denser corners in the COUNT only, query and map (12,000 per km2 with o4; triples stay 5,000)** | **113 / 93** | **105 / 84** |
| denser corners in the count only, 8,000 per km2 | 104 / 87 | |
| denser corners in the count only, 16,000 per km2 | 113 / 95 | |

Corner selection by a local rule (the strongest within r, no count per area; `harris05_l6`, `_l8`, `_l10`), found
again / chance at 3 m (`ft_local_split.py`; miss clusters = frames 616-1241, 6066-6741, from 10266):

| Selection | Map per km2 | Per image | All | Miss clusters | Other frames |
|---|---|---|---|---|---|
| top 5,000 per km2 (frozen) | 4,807 | 72 | 0.481 / 0.147 | 0.436 / 0.151 | 0.521 / 0.142 |
| strongest within 6 m | 7,494 | 114 | 0.340 / 0.200 | 0.330 / 0.200 | 0.349 / 0.200 |
| strongest within 8 m | 4,107 | 64 | 0.262 / 0.109 | 0.257 / 0.109 | 0.266 / 0.109 |
| strongest within 10 m | 2,621 | 41 | 0.212 / 0.069 | 0.216 / 0.068 | 0.208 / 0.070 |

- More query corners in the triples hurt: the true group comes first less often (139 -> 103 -> 64 on 1.27 km2).
  Probable reason (not measured): the query triples are then built from points the map does not have.
- A second landmark type mixed into the triples hurts as well (as in part 3 without directions). Probable reason
  (not measured): the LSD points are found again less often than the corners and dilute the triples.
- The local selection is found again half as often at the same density, in the miss clusters as elsewhere.
  Probable reason (not measured): it keeps the weak corners of empty areas (fields, canopy), which do not repeat.
- **The denser set in the count only helps**: the triples and votes stay those of the frozen variant, and the count
  of each group (and its chance table) uses 12,000 corners per km2 with o4 directions on both sides (option
  `count_x` of `aerial/tri_gpu.TriGpuEngine`, `run.py --count-variant d_harris05_d12k_ow4_z19`). On the query side
  only, it does not help (93 / 77; 25 km2: 85 / 74): the map must hold the same denser corners. Not-in-map
  test (the place removed from the triple map and from the count set): 0 of 204 answered, single images and
  strips. The gain ends at 12,000 per km2 (16,000: 113 / 95). Cost: 29 ms per drone image (22 ms with 5,000),
  150-175 count landmarks per image; map 11,800 per km2 (about 29 million points at 2,460 km2, about 4 GB of
  chunk files), detector 3.7 s per km2 plus the tile decode on one core.

**Funnel of the true votes (ORACLE, 625 km2, single images, frozen variant + dense count;
`scripts/aerial/ft_funnel.py`, `diag/ft_funnel_ft-tune-B12.5km-c64_f10n10_cd12k-s0.csv`).** Median query triples per
query at each step on the way to a true vote at the true pose; "verified" = the true group among the 8 groups of the
single-map run:

| Step | Verified (92 queries) | Vote loses (112) |
|---|---|---|
| formed (the pool rule on the query, duplicates removed) | 1,206 | 1,054 |
| all 3 corners found again (2 m), among all formed | 75 | 19.5 |
| kept by the query cap (1,024, largest span first) | 1,024 | 1,024 |
| all 3 corners found again, among the kept | 64.5 | 18 |
| the map triple of those corners is in the map pool (8 nearest on the map side) | 43 | 11 |
| it survives the stop list (cap_random 20%) | 31 | 7 |
| it passes the lookup tolerance (2 m, Euclidean over the 5 numbers) | 20.5 | 5 |
| it passes the direction test (10 deg) | 16 | 2 |

- The largest loss is the corners: only 6% of the query triples have all three corners found again (2% for the
  queries whose vote loses).
- After that, each step loses a fifth to a third: the map pool (the 8 nearest neighbours of a corner differ between
  the views), the stop list (built when the candidates had to be limited), the lookup tolerance and the direction
  test. With the direction test removing 97% of the chance candidates, the lead asked for E1-E3 below.

**E1-E3: the steps after the corners** (tune, frozen variant + dense count set; single images with the query cap
1,024, strips of 7 with 4,096; 0 wrong place in every row; "verified" = the true group among the 8 groups;
`scripts/aerial/ft_e.sh`):

| Map | Change | Single: found / verified | Strip: found / verified | Candidates per single query, before / after the direction test | Map triples per km2 |
|---|---|---|---|---|---|
| 25 km2 | baseline (stop list 20%, tolerance 2 m, map take 8) | 105 / 129 | 112 / 131 | 9.2M / 0.32M | 62,854 |
| 25 km2 | E1: no stop list | 105 / 132 | 112 / 134 | 13.4M / 0.50M | 78,567 |
| 25 km2 | E3: tolerance 2.5 m | **113 / 141** | 117 / 139 | 17.4M / 0.62M | 62,854 |
| 25 km2 | E3: tolerance 3 m | 112 / 135 | **124 / 146** | 28.5M / 1.0M | 62,854 |
| 100 km2 | baseline | 102 / 119 | 105 / 119 | 35.7M / 1.0M | 63,582 |
| 100 km2 | E1: no stop list | 104 / 127 | 105 / 130 | 52.7M / 1.57M | 79,477 |
| 100 km2 | E3: tolerance 2.5 m | **108 / 134** | 115 / 134 | 68.2M / 1.90M | 63,582 |
| 100 km2 | E3: tolerance 3 m | 102 / 126 | **121 / 139** | 111.5M / 3.13M | 63,582 |
| 25 km2 | E2: map pool with take 12 (query take 8; `run.py --map-take 12`) | 93 / 111 | 99 / 106 | 14.9M / 0.50M | 150,757 |

Funnel of the vote losers (100 km2, single images, ORACLE; median true triples per query, after the stop list /
the lookup / the direction test): baseline 6 / 3 / 2 (winners 26 / 17 / 14); E1 7 / 4 / 2 (36 / 25 / 19); E3 2.5 m
5 / 4 / 2 (25 / 22 / 16). Each change helps the queries close to the edge; the queries whose vote loses keep about 2
true votes, limited by the corners found again (12-13 true triples of 1,024). Not-in-map test (flight area, the
place removed from the map and the count set): 0 of 204 answered with the tolerance 2.5 m (single images and
strips) and 3 m (strips).

- **The lookup tolerance is the gain** (E3): 2.5 m for single images (25 / 100 km2: 113 / 108 found against 105 /
  102), 3 m for the strips of 7 with the cap of 4,096 (124 / 121 against 112 / 105), no wrong place, and no answer to
  a not-in-map query. The direction test removes the chance candidates that a wider tolerance lets in; the cost is
  1.9-3.1 times more candidates before the test.
- Without the stop list (E1) a few more true groups are verified (+3 to +11) but hardly more queries are answered
  (+0 to +2), at 1.5 times the candidates.
- A larger map pool (E2, take 12 on the map side) is worse: 2.4 times the map triples dilute the vote (verified 111
  against 129). Take 16 and 100 km2 were not run (the GPU went to the report part of the pieces agent).
- The vote losers stay limited by the corners found again; E1-E3 help the queries close to the edge.

## F. The direction in the lookup key (design note, not built)

Today the lookup enumerates every candidate within the tolerance of the 5-number triple descriptor and the direction
test removes 97% afterwards (625 km2: 214 million enumerated, 6.5 million kept; at 2,460 km2 about 840 million and
25 million).

- **Key:** for a triple (A, B, C) in its canonical order, the three corner directions relative to the side AB:
  d_k = (dir_k - angle(AB)) modulo 90 deg, k = A, B, C. They do not change with the heading, so query and map
  triples compare them directly. Three more key dimensions, periodic, with cells of 10 deg (9 cells each over 90
  deg); the candidate rule becomes |d_k(query) - d_k(map)| <= 10 deg for the three corners plus the present
  5-number tolerance. The angle of AB itself has an error (a 10 m side with 1 m point error gives up to 6 deg),
  which the test of today avoids by using the heading of the full triple fit; a key test should use a tolerance of
  about 12-15 deg, or test the three direction DIFFERENCES between the corners (d_B - d_A, d_C - d_A), which do not
  depend on the angle of AB at all (two dimensions instead of three).
- **What it saves:** the chance candidates fall to about (2 x 10 / 90)^2-3 of today's, 1-5%, as measured (3%); the
  lookup then enumerates about 25 million instead of 840 million candidates per query at 2,460 km2, which one pass
  holds (8 bytes each: 0.2 GB), so the single map would need no pieces for the candidate memory (the map itself
  still needs about 3.8 GB on the GPU and the stop list a lean host build, `docs/aerial_satellite.md` 17.1).
- **What it costs:** per map triple 3 more numbers (12 bytes as float32, or 3 bytes as 8-bit angle codes) in the
  layout; with the in-place lookup without stored descriptors (`fmt=none`) the directions are read from the objects
  (one direction per map object: 4 bytes per object, no per-triple cost) and the cell of a triple gets 2-3 more key
  dimensions (the grid has 9^2-9^3 times more cells, mostly empty: the occupied-cell table grows with the triples,
  not with the cell count). The query side: 6 orderings x 3 directions per probe, negligible.
- **For LiDAR** the same key works with the horizontal direction of each object (NaN objects: a separate key value
  that matches everything, so round objects keep today's behaviour).

## D. Plots

`scripts/aerial/ft_plots.py`, `data/work/demos/aerial/fig/night/` (plain, 150 dpi):

- `found_again_vs_chance.png`: found-again share against chance share per detector (tune, 3 m, truth side; one
  point per detector; the diagonal is chance level). Harris corners lie highest above the diagonal; every learned
  detector lies close to it.
- `candidates_found_vs_area.png`: left, candidates per query (median, after the direction test when it is on)
  against the map area, without and with the edge directions and with the lookup tolerance of 2.5 m (single images);
  right, found on tune (single map, cap 64 M) against the map area, single images and strips of 7: without the
  directions, with the directions, with the dense count set, the strips with the query cap of 4,096, and the lookup
  tolerance of 2.5 m (single images) / 3 m (strips; 25 and 100 km2 only). The dense count set does not change the
  candidates, so it has no line on the left.

## G. The options of the night: default, use for LiDAR, cost

All are off by default; with them off the code path is the one of the LiDAR identity runs (Glen Shields validation,
523 of 523 same status for `ours_gpu_tri_comb` and `v3_quat_nb_q8`; `docs/boreas_log.md` 2026-11-23). Costs: map
5,000 corners per km2 (4,857 measured), dense count set 11,623 per km2, 72 query landmarks (single image), 165 count
landmarks. Engine times are medians under load from other jobs (they vary by 2x between runs); the host-count times
are from a one-core CPU benchmark with uniform points at the measured densities (25 km2).

| Option | Default | Use for LiDAR landmarks | Cost per km2 of map | Cost per query |
|---|---|---|---|---|
| Direction test of the candidates (`extra['dir_filter_deg']`, `TripleBackend.set_directions`, kernel `s2_dir`) | 0 = off | a horizontal direction per landmark (wall edge, normal of a vertical plane, footprint axis) modulo 180 deg, 90 deg for building corners; NaN for round objects (trunks, poles): no test. Needs the heading of the fit; with the upright-free voting (3D rotation) the test must compare axes turned by the full rotation (not built) | 4 bytes per landmark on the GPU (19 kB); extraction of o4 with the corners 2.8 s on one core (9 s with the tile decode) | all candidates are enumerated before the cap and tested once (25 / 100 / 625 km2: 9.2 / 36 / 214 M); 100 km2 0.20 -> 0.21 s; with the count test 0.23 s; 625 km2 0.75 -> 0.93 s; front end 22 ms per drone image (Harris alone 4 ms) |
| Direction test in the count (`extra['dir_count_deg']`; host count `aerial/tri_gpu.DirCount`; `extra['recount']` = the host count without the test, a check) | 0 = off | the same directions in the count of each group and in the chance rate (x 2 tol / period) | host k-d tree over the map: about 50 bytes per landmark (0.25 MB), 5 ms to build | 8 groups + 32 shifted poses of the local term, 0.28 ms each on one core (0.16 ms without the test): about 11 ms |
| Dense count set (`TriGpuEngine(count_x=, count_dir=)`, `run.py --count-variant`) | None = off | triples on the stable sparse landmarks, the count on a denser set with directions (weaker poles and trunks, wall segments with their normals); the map must hold the same set (query side only: no gain) | 11,623 points (0.6 MB host k-d tree, 1.4 MB chunk files with all fields); extraction about 12 s on one core (290 km2 per hour per core); chance table 0.11 s on one core | 165 count landmarks per image (7 ms more front end: 29 ms); 40 count calls of 0.92 ms: about 37 ms on one core |
| Lookup in pieces (`TripleBackend.dir_chunk`, 128 query triples) | no switch of its own: runs only inside the direction test (off with it); `dir_chunk` >= the query cap gives one pass | the same, whenever the direction test is on and a query has many triples (submaps, large maps) | none | the same kept candidates; GPU working memory of one piece instead of all candidates (625 km2, strip of 7, cap 4,096: 574 M candidates = 4.6 GB of keys in one pass; 18 M per piece); 8 pieces per single image, 32 per strip; time not measured apart |
| Map take (`run.py --map-take`, map pool with more neighbours than the query pool) | 0 = the query take | for objects missing in the scan (occlusion), so the map pool still holds the triple of the visible ones; measured worse here, so off; needs its own measurement on Boreas | take 12 instead of 8: 151 k instead of 63 k map triples (2.4x; GPU map 1.9 instead of 0.9 MB) | 1.6x the candidates (25 km2: 14.9 M against 9.2 M), 0.157 against 0.063 s; found 93 against 105 |

## Commands

From the repository root (`M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python"`; GPU jobs through
`scripts/tools/gpu_lock.sh shared`):

    $M scripts/aerial/det_run.py --detectors harris05_d5k_ow4 harris05_d5k_ow6 harris05_d12k_ow4 --zooms 19   # corners with directions
    $M scripts/aerial/dir_study.py --dets harris05_d5k_ow4 harris05_d5k_ow6 --tol 5 10 15                     # A.1
    N=6 DETS=harris05_d5k_ow4 bash scripts/aerial/ft_dir_frontend.sh 24.8      # map directions, +-24.8 km (frozen)
    N=6 DETS=harris05_d12k_ow4 bash scripts/aerial/ft_dir_frontend.sh 24.8     # dense count set, +-24.8 km
    bash scripts/aerial/ft_m1.sh small; bash scripts/aerial/ft_m1.sh big       # A.3 (M1)
    bash scripts/aerial/ft_freeze.sh; bash scripts/aerial/ft_decision.sh       # A.4
    bash scripts/aerial/ft_front.sh; bash scripts/aerial/ft_front2.sh; bash scripts/aerial/ft_local.sh   # E
    bash scripts/aerial/ft_cd12k_big.sh                                        # dense count set at 100 and 625 km2
    env -u PYTHONPATH uv run python scripts/aerial/ft_table.py 'ft-tune-*'     # every table of the runs
    $M scripts/aerial/ft_oracle_count.py --map big_d_harris05_d5k_z19 --half 5000 --poses 512   # oracle margin
    $M scripts/aerial/ft_hyp_recount.py --hyp pc-tune-B5km-single-g512-s0      # recount of the pieces hypotheses
    $M scripts/aerial/ft_lr_score.py --hyp pc-tune-B5km-single-g512-s0         # likelihood-ratio check
    $M scripts/aerial/ft_fail.py --hyp pc-tune-B12.5km-P5-dir-g512-s0 --figs 3  # failure analysis (E)
    $M scripts/aerial/attr2_study.py                                           # B.2
    data/work/envs/kpts/.venv/bin/python -I scripts/aerial/kp_learned.py --det dedode2 --res 0.5   # B.1 (GPU)
    env -u PYTHONPATH uv run python scripts/aerial/ft_plots.py                 # D
    bash scripts/limits/runs.sh gs-validation:ft-id-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8
    env -u PYTHONPATH uv run python scripts/limits/compare.py ft-id-gs-val:ours_gpu_tri_comb ref2-gpu-gs-val:ours_gpu_tri_comb
