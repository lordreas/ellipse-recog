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

PLACEHOLDER_A3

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

PLACEHOLDER_D

## Commands

PLACEHOLDER_CMD
