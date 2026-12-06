# Baseline scale: BEVPlace++ and the other baselines on the largest joint map and in forests

Branch `baseline-scale` (from `nclt-diagnosis`), 2026-12-06. Code: [scripts/baseline_scale/](../scripts/baseline_scale/).
Outputs: `data/work/demos/baseline_scale/` (plan, runs, `report.md`, `forest/forest.md`, logs).

RESULTS_SUMMARY

## 1. Task 1: the largest joint map

### 1.1 Map

- **Sources on disk** (each sequence in its own frame: own yaw, own place, 5 km gaps, as the map-size study
  `scripts/mapsize`): KITTI 00-21 (44.3 km), MulRan DCC / KAIST / Riverside 01-03, NCLT all 10 sessions, Boreas
  13 drives with LiDAR poses (2020-11-26 to 2025-08-13), Wild-Places K-01..04 and V-01..04, DigiForests (13 sessions
  of 7 plots, 6.1 km), Oxford Spires development sites (Christ Church, Keble College, Observatory Quarter; 9 sequences
  with ground truth). Blenheim Palace, New College, Bodleian Library and the Spires validation sequences were not read.
  Sum of the map path on disk: about 447 km.
- **Place rule** (as the study): a query set gets no part of its own place. KITTI query sets: no KITTI 00 and 05 (the
  two query sequences), no KITTI part in steps 10-300 (study), the other 20 KITTI drives in step `full`; DCC 02: no DCC
  session; NCLT: no NCLT session.
- **Steps**: own map; 10, 30, 100, 300 km (the parts and cuts of the study, unchanged); `full` = every part of the
  row. Row `all`: every data set; row `car`: KITTI, MulRan, Boreas (same kind of scene).
- **Entries**: own map one per 1 m, distractors one per 2 m (study).

| Plan (query sets) | Row | Parts | km at full | Entries at full (own + distractors) |
|---|---|---|---|---|
| KITTI (kitti00, kitti05) | all | 82 | 441.2 | 1,579 / 496 + 152,270 |
| KITTI | car | 42 | 342.6 | 1,579 / 496 + 107,264 |
| DCC 02 | all | 81 | 432.5 | 3,645 + 148,634 |
| DCC 02 | car | 41 | 333.9 | 3,645 + 103,628 |
| NCLT (nclt0204, nclt0317) | all | 74 | 391.7 | 6,749 + 128,723 |
| NCLT | car | 44 | 348.5 | 6,749 + 109,742 |

### 1.2 Queries and thresholds

- 1,000 queries each, evenly spread, fixed: `kitti00` (KITTI 00 frames 3200-4540, map 0-2999), `kitti05` (KITTI 05
  frames 1200-2760, map 0-999; split of the BEVPlace++ code), `dcc02` (DCC 02 against DCC 01), `nclt0204` and
  `nclt0317` (2012-02-04 and 2012-03-17 against 2012-01-15). kitti05 and nclt0317 are the new sets.
- Frozen thresholds (no change): KITTI the stage-1 split (`kitti_baselines/sem/thresholds.json`: BEVPlace++ 66,
  EgoNN 75, Scan Context 0.886); MulRan part B multi-session (58, 99, 0.840); NCLT part C (28, 77, 1.0).

### 1.3 Method of the run

- One pass per (method, query set, row). The own map is first in the table, so the map of each step is an entry
  prefix. Each query is described once; for each step the method's full search (BEVPlace++: global top-1, then the
  RANSAC of the local features; EgoNN: the same; Scan Context: ring-key top 10, then the column-shift distance) runs
  on the step's map, once more on its distractor parts only (out-of-map run: every answer is false) and once on the
  own map. The answer of a step is what a separate run on that map gives.
- **BEVPlace++ out of core**: the global descriptors (8,192 float32, 32 KB per entry) stay in the part files
  (memory maps). The GPU holds a float16 copy (16 KB per entry), filled in chunks of 8,192 rows. Per search the
  float16 top 32 are re-ranked with the exact float32 rows from the memory maps, so the top-1 is the float32 top-1.
  The local features (keypoints and 128-d float16 descriptors) are read from memory maps for the candidate only.
  The study's part writer holds a whole part in memory and was killed at 10 GB on the 19,390-entry Boreas drive; a
  streaming writer (same values, same files) replaced it for parts above 4,000 entries.
- Rules: BEVPlace++ under `mem_run.sh 24`, Scan Context and EgoNN under 10 GB; GPU jobs under the shared lock (other
  agents worked on the machine, so the times are indicative); 4 cores.

TASK1_RESULTS

## 2. Task 2: forests

### 2.1 Protocol (the query sets and limits of our stored rows)

- **Wild-Places, Venman**: the 12 session pairs of TreeLoc++ (query V-0a, map V-0b). Queries and in-map flags: the
  rows of our runs (`forest/results/rel_tuned_<pair>.csv`; a query id is the row of the TreeLoc++ frame list, whose
  first column is the Wild-Places submap). Map: the submaps of the TreeLoc++ frames of the map session (1,451 to 2,409).
  Truth: the Wild-Places pose plus the constant session offset of the pair (`runs/venman/offset_<pair>.json`), as our
  rows. Found: within 1 m and 5 deg in 3D; wrong: answered and not found (our rows' rule).
- **DigiForests**: across sessions, map = all scans of the 2023-03 session of plot C1, D2, M2; queries = all scans of
  the 2023-10 and 2024-07 sessions. In map: a map scan within 5 m. Found: 1 m and 5 deg in 3D (also 2D).
- **Input**: the query cloud is levelled from its own ground (`forest/digiforests.level_transform`, no pose); the
  map clouds are levelled with the roll and pitch of their pose (map builder). Then BEVPlace++ as on the car data
  (public weights, 40 m top view, 0.4 m cells, RANSAC of the local features). Scan Context (CPU, cheap) as a second
  baseline. EgoNN was not run here.
- **Thresholds**, development pairs named before the runs: Wild-Places q04_m03 (the tune pair of our rows),
  DigiForests C1 2023-10 -> 2023-03. Value: the lowest score with no wrong answer on that pair. BEVPlace++ 144
  inliers (Wild-Places), 53 inliers (DigiForests); Scan Context 0.971 and 0.869. The other pairs ran once.
- A first Wild-Places run read the query id as the submap index (wrong cloud for every query); it was discarded and
  run again with the frame-list mapping before any threshold was read.

### 2.2 Results

Wild-Places Venman, 11 report pairs (5,583 queries, 5,520 in map); our rows count all queries:

| Method | Found | Wrong | R@1 at 5 m (first candidate, before the threshold) | ms per query |
|---|---|---|---|---|
| Ours, tree observations of TreeLoc++, 3D fit (stored) | 5,534 | 34 | - | 270 (engine) |
| TreeLoc++ first answer (stored) | 5,278 | 305 | - | - |
| BEVPlace++ (threshold 144) | 41 | 0 | 24.1% | 58-86 |
| Scan Context (threshold 0.971) | 53 | 71 | 26.4% | 10 |

Pair q03_m04 (our stored row "543 of 543 in map"): BEVPlace++ 9 found, 0 wrong, R@1 36.3%. Without a threshold its
first candidate is within 5 m for 8.8-39.9% of the in-map queries per pair. Check (diagnosis, 108 queries of the
development pair): with the query levelled by its ground-truth roll and pitch, R@1 is the same (40.7% against 40.7%),
so the levelling of the query is not the cause.

DigiForests across sessions (in-map queries; our rows: the frozen generic objects, `dfa_<plot>_x_frozen.csv`):

| Query session -> 2023-03 | In map | BEVPlace++ found / wrong (R@1) | Scan Context found / wrong | Ours found / wrong |
|---|---|---|---|---|
| C1 2023-10 (development of the baselines) | 449 | 37 / 0 (35.6%) | 1 / 0 | 298 / 4 |
| C1 2024-07 | 280 | 2 / 0 (23.2%) | 0 / 0 | 98 / 1 |
| D2 2023-10 | 343 | 129 / 5 (48.4%) | 0 / 2 | 207 / 3 |
| D2 2024-07 | 248 | 8 / 0 (9.3%) | 0 / 0 | 75 / 5 |
| M2 2023-10 | 213 | 76 / 16 (61.0%) | 0 / 0 | 18 / 4 |
| M2 2024-07 | 159 | 12 / 5 (32.7%) | 0 / 0 | 15 / 1 |
| Test sessions (5) | 1,243 | 227 / 26 | 0 / 2 | 413 / 14 |

D2 (our stored row 282 of 591): BEVPlace++ 137 of 591, 5 wrong. In 2D (1 m, 5 deg yaw) BEVPlace++ has 134 + 8 found on
D2 (the 3D limit removes 5).

Reading: in the forest, BEVPlace++ with its public weights finds few places. Its first candidate is right for a
quarter of the Wild-Places queries and the threshold that gives no wrong answer on the development pair keeps 41 of
5,583 (ours 5,534 on the tree observations of TreeLoc++). On DigiForests it finds about half of what our generic
objects find (227 against 413 on the test sessions), with more wrong answers (26 against 14); it is better than ours
on plot M2 (88 against 33). Scan Context gives almost no answer at a threshold without wrong answers.

Outputs: `data/work/demos/baseline_scale/forest/` (per-query `wp_<pair>_<method>.jsonl`, `df_<session>_<method>.jsonl`,
`forest.md`).
