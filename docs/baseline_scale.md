# Baseline scale: BEVPlace++ and the other baselines on the largest joint map and in forests

Branch `baseline-scale` (from `nclt-diagnosis`), 2026-12-06. Code: [scripts/baseline_scale/](../scripts/baseline_scale/).
Outputs: `data/work/demos/baseline_scale/` (plan, runs, `report.md`, `forest/forest.md`, logs).

**Summary.** BEVPlace++ does not deteriorate up to the full joint map on disk (392-441 km, up to 153,849 entries):
the same found / near / wrong as on its own map in all five query sets and both rows (one loss of 510 on KITTI 00), no
answer in another data set, no out-of-map answer. Retrieval grows from 2.5 to 4 ms, the GPU table to 2.5 GB. Scan
Context keeps its precision but loses up to 10 points of recall@1; EgoNN is flat to 300 km. In the forest BEVPlace++
finds 41 of 5,583 Wild-Places queries (ours 5,534) and 227 of 1,243 DigiForests test queries (ours 413).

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

### 1.4 BEVPlace++ results (own map against step full; every step in `report.md`)

Form (b), all 1,000 queries: found / near / wrong; D = answers in a distractor part; X = out-of-map answers (the
same step without the own map). R@1 = first candidate within 5 m, before the threshold, over the positives (an own
entry within 5 m). Best distractor: highest inlier count of the best distractor candidate (step full, any query)
against the median inlier count of the true candidate on the positives.

| Query set | Row | km / entries at full | Own map: found / near / wrong | Full: found / near / wrong | D | X | R@1 own -> full | Best distractor inliers (true median) | Threshold |
|---|---|---|---|---|---|---|---|---|---|
| kitti00 | all | 441 / 153,849 | 510 / 0 / 0 | 509 / 0 / 0 | 0 | 0 | 100.0 -> 100.0 | 52 (184) | 66 |
| kitti00 | car | 343 / 108,843 | 510 / 0 / 0 | 509 / 0 / 0 | 0 | 0 | 100.0 -> 100.0 | 52 (184) | 66 |
| kitti05 | all | 441 / 152,766 | 346 / 0 / 0 | 346 / 0 / 0 | 0 | 0 | 97.5 -> 97.2 | 27 (196) | 66 |
| kitti05 | car | 343 / 107,760 | 346 / 0 / 0 | 346 / 0 / 0 | 0 | 0 | 97.5 -> 97.2 | 27 (196) | 66 |
| dcc02 | all | 432 / 152,279 | 202 / 492 / 0 | 202 / 492 / 0 | 0 | 0 | 71.3 -> 71.1 | 26 (192) | 58 |
| dcc02 | car | 334 / 107,273 | 202 / 492 / 0 | 202 / 492 / 0 | 0 | 0 | 71.3 -> 71.2 | 26 (192) | 58 |
| nclt0204 | all | 392 / 135,472 | 824 / 5 / 0 | 824 / 5 / 0 | 0 | 0 | 95.8 -> 95.8 | 14 (77) | 28 |
| nclt0204 | car | 348 / 116,491 | 824 / 5 / 0 | 824 / 5 / 0 | 0 | 0 | 95.8 -> 95.8 | 14 (77) | 28 |
| nclt0317 | all | 392 / 135,472 | 811 / 3 / 0 | 811 / 3 / 0 | 0 | 0 | 92.8 -> 92.8 | 15 (70) | 28 |
| nclt0317 | car | 348 / 116,491 | 811 / 3 / 0 | 811 / 3 / 0 | 0 | 0 | 92.8 -> 92.8 | 15 (70) | 28 |

- Form (a), papers' rule (positives: true by place / by pose (answers, wrong)): identical at the own map and at
  full in every row: kitti00 507 / 507 (507, 0), kitti05 278 / 278 (278, 0), dcc02 547 / 202 (650, 103; the 103 are
  answers 5-15 m off, the MulRan truth offset of part B), nclt0204 810 / 805 (810, 0), nclt0317 798 / 795 (798, 0).
- The one loss (kitti00, 510 -> 509) is at step full. No answer of any step lies in a distractor part, and no
  out-of-map run gives an answer (0 of 1,000 at every step, every query set, both rows).
- Does a distractor win the retrieval? On the positives, the first candidate is a distractor for 0 (kitti00,
  nclt0204), 3 (kitti05), 15 (dcc02) and 1 (nclt0317) of the queries at step full; on all queries for 455 / 527 / 42
  / 0 / 1 (mostly queries without an own-map entry nearby). The pose check then rejects them: the best distractor
  reaches at most 52 inliers (KITTI queries, from the other KITTI drives added at step full; at 300 km without KITTI
  parts: 16), against a threshold of 66 and a median of 184 for the true candidate. The global similarity of the best
  distractor also grows with the map (kitti00 median 0.39 at 10 km, 0.49 at full; true median 0.90).
- Distractor sources with at least half the threshold score at full: KITTI drives for kitti00 (19 queries), MulRan
  and DigiForests for NCLT (2-4 queries), none for kitti05 and dcc02.
- float16 table: in 2-15 of 1,000 queries per step the float16 top-1 was not the float32 top-1; the re-rank corrects
  them.

**Time and memory against the map size** (median per query; shared GPU, other jobs running):

| Stage | Own map (0.5k-6.7k entries) | 300 km (92k-124k) | Full (107k-154k) | Law |
|---|---|---|---|---|
| Descriptor (top view, network, local features) | 56-64 ms | same | same | constant |
| Retrieval (float16 GEMV, top 32, float32 re-rank) | 2.4-2.6 ms | 3.3-3.6 ms | 3.5-4.0 ms | 2.4 ms + about 10 us per 1,000 entries (log-log slope 0.15-0.18 over 30 km .. full) |
| Pose (RANSAC of the local features) | 14-17 ms | same | same | constant |
| GPU table | - | - | 1.8-2.5 GB | 16.4 KB per entry (float16) |
| Disk | - | - | 35-43 GB | 32.8 KB global (float32) + 247-281 KB local features per entry |

The descriptor time is 56-64 ms here against 16.5 ms in part A (exclusive GPU); the difference is the shared GPU and
CPU. The host peak (8-11 GB resident) counts the file pages of the memory maps; the heap of the process is small
(load 3-7 s). Linear extrapolation: 1,000 km at the Boreas density (about 350,000 entries) needs 5.7 GB of GPU
table and about 6 ms retrieval.

### 1.5 Scan Context and EgoNN

Scan Context (all steps to full; CPU, 9.8 KB per entry in memory):

| Query set | Row | Own: found / near / wrong | Full: found / near / wrong | D / X | R@1 own -> full | Positives where a distractor wins | Best distractor similarity (true median) | Threshold |
|---|---|---|---|---|---|---|---|---|
| kitti00 | all | 361 / 0 / 0 | 361 / 0 / 0 | 0 / 0 | 98.0 -> 97.8 | 8 | 0.854 (0.916) | 0.886 |
| kitti05 | all | 172 / 0 / 0 | 171 / 0 / 0 | 0 / 0 | 95.8 -> 85.6 | 31 | 0.794 (0.900) | 0.886 |
| dcc02 | all | 140 / 437 / 0 | 130 / 435 / 0 | 0 / 0 | 72.2 -> 67.9 | 112 | 0.824 (0.898) | 0.840 |
| dcc02 | car | 140 / 437 / 0 | 131 / 435 / 0 | 0 / 0 | 72.2 -> 68.0 | 111 | 0.824 (0.898) | 0.840 |
| nclt0204 | all | 0 (threshold 1.0) | 0 | 0 / 0 | 72.1 -> 65.5 | 222 | 0.916 (0.807) | 1.0 |
| nclt0317 | all | 0 (threshold 1.0) | 0 | 0 / 0 | 59.4 -> 52.1 | 299 | 0.914 (0.777) | 1.0 |

The KITTI car rows equal the all rows (the distractors that matter are KITTI drives). Scan Context loses retrieval
with the map size: R@1 falls by 4-10 points at full, and on NCLT the best distractor is more similar than the true
place (0.92 against 0.81). At its frozen thresholds it still gives no false answer; the threshold of NCLT (1.0)
gives no answer at all. Retrieval: brute force over the ring keys, 0.04-0.2 ms at the own map, 3-8 ms at full
(log-log slope 0.74-1.19, linear in the entries).

EgoNN (released weights, GPU; global descriptor 256 float32 in memory, local features memory-mapped). Its parts end
at 300 km in the `all` rows and at 100 km in the `car` rows (section 1.6):

| Query set | Row | Largest step: km / entries | Own: found / near / wrong | Largest step: found / near / wrong | D / X | R@1 own -> largest | Best distractor inliers (true median) | Threshold |
|---|---|---|---|---|---|---|---|---|
| kitti00 | all | 300 / 119,897 | 500 / 0 / 0 | 500 / 0 / 0 | 0 / 0 | 99.0 -> 99.0 | 39 (107) | 75 |
| kitti00 | car | 100 / 41,944 | 500 / 0 / 0 | 500 / 0 / 0 | 0 / 0 | 99.0 -> 99.0 | 40 (107) | 75 |
| kitti05 | all | 300 / 118,814 | 265 / 0 / 0 | 265 / 0 / 0 | 0 / 0 | 95.8 -> 95.8 | 30 (102) | 75 |
| kitti05 | car | 100 / 40,861 | 265 / 0 / 0 | 265 / 0 / 0 | 0 / 0 | 95.8 -> 95.8 | 41 (102) | 75 |

| dcc02 | all | 300 / 123,625 | 56 / 148 / 0 | 56 / 148 / 0 | 0 / 0 | 71.6 -> 71.6 | 25 (91) | 99 |
| dcc02 | car | 100 / 43,789 | 56 / 152 / 0 | 56 / 152 / 0 | 0 / 0 | 71.6 -> 71.6 | 25 (91) | 99 |

(The own-map near count of dcc02 differs between the two rows, 148 against 152: the EgoNN pose step is not
deterministic between runs.) EgoNN nclt0204 and nclt0317 (both rows) did not run: stopped by the lead on 2026-12-07
to free the GPU.
EgoNN does not deteriorate either: on KITTI no distractor wins its retrieval on the positives; on DCC 02 a distractor
wins it for 27 of 788 positives (the recall@1 over the positives is unchanged because those queries had no right
first candidate before), and the best distractor stays below 55% of the threshold. Retrieval is a brute-force L2 on the processor: 0.1-0.2 ms at the own map, 8 ms at
100 km and 24-28 ms at 300 km (linear in the entries, 1 KB per entry in memory). The descriptor took 110-600 ms per
query in these runs (MinkowskiEngine on a loaded machine; part A: 18.8 ms).

### 1.6 What did not run

- EgoNN at step full: its descriptors of the two Boreas drives of 2025-08-13 (19,320 entries) cost about 0.25-0.6 s
  per scan on the shared machine (2-3 h) and held the shared GPU lock against an exclusive job of another agent; the
  job was stopped. EgoNN runs to the largest step whose parts exist (the study's cut part of 2025-08-13-07-54 gives
  300 km in the `all` rows; the `car` rows end at 100 km). Its KITTI 12-21 and DigiForests parts were not computed.
- EgoNN nclt0204 and nclt0317 (both rows): not run; stopped by the lead on 2026-12-07 to free the GPU.
- Scan Context and BEVPlace++ ran every step of every row.

## Verdict

BEVPlace++ does not deteriorate with the map size up to the full map on disk (392-441 km, 135,000-154,000 entries, five
query sets, both rows): found, near and wrong stay the same (one loss of 510 on KITTI 00), no answer lands in another
data set, and no out-of-map query gets an answer. The distractors come closer with the size (best distractor 52
inliers against a threshold of 66 at full on KITTI, from the other KITTI drives), but the RANSAC check of the local
features keeps a margin; retrieval time grows from 2.5 to 4 ms and the GPU table to 2.5 GB. For BEVPlace++ the
cross-dataset localisation at this size is not a hard problem. Scan Context keeps its answers (precision) but loses
recall@1 (up to 10 points); EgoNN (to 300 km) stays flat like BEVPlace++. If the baselines are to fail at scale, the
map must grow well beyond 450 km or hold many more drives of the same city and sensor (the other KITTI drives were the
closest distractors).

In the forest the picture is the other way round: BEVPlace++ with its public weights finds 41 of 5,583 Wild-Places
queries at a threshold without wrong answers (first candidate right for 24%), and 227 of 1,243 DigiForests test
queries (ours 413). The forest is where our rows lead; on Wild-Places our rows use the tree observations of
TreeLoc++, BEVPlace++ the raw submap.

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

BEVPlace++ trained on forest data (rows `bevplace_rt`, `bevplace_map`): [baseline_forest_retrain.md](baseline_forest_retrain.md).
Retrained on other forest places: Venman 311 found / 17 outside 1 m, 5 deg / 0 wrong places (R@1 96.4%), DigiForests
313 / 30 / 0 in map (R@1 68.6%); trained on the map session: 96 / 4 / 0 and 248 / 26 / 0.

## 3. Descriptor bits (2026-12-07; processor only, stored files read as memory maps, no new descriptor)

Code: [bits.py](../scripts/baseline_scale/bits.py) (`run`, `table`). Output: `data/work/demos/baseline_scale/runs/bits_<set>_<method>.json`.

### 3.1 Raw size per map entry

| Method | Stored on disk | Held at the search |
|---|---|---|
| BEVPlace++ global | 8,192 float32: 32,768 B = 262,144 bit | float16 table on the GPU: 16,384 B = 131,072 bit (float32 rows re-read for the top 32) |
| BEVPlace++ local features | 247-263 KB (about 950-1,010 key points x 260 B: 2 int16 + 128 float16) | memory map, read for the first candidate only |
| Scan Context | 20 x 60 float32: 4,800 B = 38,400 bit | float64 descriptor + ring key: 9,760 B = 78,080 bit |
| EgoNN global | 256 float32: 1,024 B = 8,192 bit | the same, in memory |
| EgoNN local features | 67 KB (about 128 key points x 524 B: 3 + 128 float32) | memory map, read for the first candidate only |

### 3.2 Effective bits of the retrieval similarity

Chance distribution: probes = the entries of the query set's own map (KITTI 00: all 1,579; DCC 01 and NCLT
2012-01-15: 2,000 random), against every entry of the other data sets' parts of the `all` joint map (the query's own
data set left out: KITTI 01-21 for KITTI 00, the other MulRan places for DCC 02). Similarity as the retrieval:
BEVPlace++ dot product of the unit global descriptors (float32); EgoNN minus the L2 distance. Bits of a stored answer =
-log2 (share of chance pairs at or above the stored similarity of its first candidate, own-map step); above the
start of the top 0.1% the tail is an exponential fit, and similarities above the largest chance value are
extrapolated (column "extrapolated"). Labels of the answers as the evaluation (found / near / wrong / refused at the
frozen threshold). Entries for 1 chance entry = 1 / share at the median (10%) similarity; km at 349 entries per km.

| Method, query set | Chance pairs | Effective dimension (1 / variance) | Answers | Bits: median / 10% / 1% | Extrapolated | Entries (km) for 1 chance entry above the median | ... above the 10% value |
|---|---|---|---|---|---|---|---|
| BEVPlace++, KITTI 00 | 2.15e8 (1,579 x 136,441) | 152 | found 510 | 50.7 / 42.7 / 27.8 | 506 of 510 | 1.8e15 (5.2e12) | 7.0e12 (2.0e10) |
| | | | refused 490 | 11.1 / 8.6 / 7.8 | 4 | 2.1e3 (6) | 400 (1.1) |
| BEVPlace++, DCC 02 | 2.67e8 (2,000 x 133,287) | 70 | found 202 | 33.5 / 24.0 / 20.0 | 192 of 202 | 1.2e10 (3.6e7) | 1.7e7 (4.8e4) |
| | | | near 492 | 41.1 / 28.1 / 18.1 | 475 | 2.3e12 (6.6e9) | 2.9e8 (8.2e5) |
| | | | refused 306 | 17.5 / 11.5 / 7.1 | 66 | 1.9e5 (545) | 3.0e3 (9) |
| BEVPlace++, NCLT 2012-02-04 | 2.57e8 (2,000 x 128,723) | 68 | found 824 | 27.1 / 20.9 / 14.3 | 501 of 824 | 1.4e8 (4.1e5) | 2.0e6 (5.7e3) |
| | | | near 5 | 23.7 / 21.3 / 21.0 | 2 | 1.4e7 (4.0e4) | 2.7e6 (7.6e3) |
| | | | refused 171 | 21.4 / 11.2 / 7.1 | 49 | 2.8e6 (8.1e3) | 2.3e3 (7) |
| EgoNN, KITTI 00 | 1.81e8 (1,579 x 114,695) | n/a (not unit length) | found 500 | 41.4 / 36.8 / 31.1 | 500 of 500 | 2.9e12 (8.4e9) | 1.2e11 (3.5e8) |
| | | | refused 500 | 27.1 / 25.1 / 23.6 | 500 | 1.4e8 (4.1e5) | 3.5e7 (1.0e5) |
| EgoNN, DCC 02 | 2.07e8 (2,000 x 103,445) | n/a | found 56 | 40.8 / 36.0 / 34.5 | 56 of 56 | 2.0e12 (5.6e9) | 6.7e10 (1.9e8) |
| | | | near 148 | 45.3 / 41.2 / 38.0 | 148 | 4.4e13 (1.3e11) | 2.6e12 (7.5e9) |
| | | | refused 796 | 31.2 / 13.4 / 10.3 | 529 | 2.4e9 (7.0e6) | 1.0e4 (30) |

- No stored answer of these runs is wrong (beyond 15 m), so there is no "wrong" row.
- Chance tail: BEVPlace++ largest chance similarity 0.572 (KITTI probes), 0.734 (DCC), 0.816 (NCLT); tail start (top
  0.1%) 0.415 / 0.625 / 0.591, exponential scale 0.017 / 0.014 / 0.020. The global descriptor of BEVPlace++ behaves
  like a random unit vector in 68-152 dimensions, not in 8,192.
- Reading: with chance places of other data sets, the median found answer lies at 27 bits (NCLT) to 51 bits (KITTI),
  and the 10% value at 21-43 bits. On NCLT a map of about 2 million entries (5,700 km) would hold one chance entry
  above the 10% value of the found similarities; on KITTI and DCC the numbers are far beyond any map. This agrees with
  the flat map-size result (section 1).
- Limits: (1) most found answers lie beyond the largest chance value (all of EgoNN, 506 of 510 BEVPlace++ on KITTI),
  so their bits are extrapolated from an exponential tail; (2) the chance pairs come from other data sets only. Places of
  the same data set and sensor are more alike: the refused KITTI 00 queries (mostly queries without a revisit) still
  have their first candidate at 11 bits median. The same-data-set chance was not measured (it needs the pose of the map
  entries to exclude the true place).
- Scan Context: left out. Its retrieval similarity is the column-shift distance (60 shifts over 1,200 cells) on the 10
  ring-key candidates; the chance distribution over 3e8 pairs is about 2e13 operations, more than 20 minutes on 3
  processor threads. EgoNN ran on the parts it has (114,695 and 103,445 entries); NCLT has no EgoNN run.
- Time: 10-20 s per measurement (3 threads, nice 19); no GPU was used.

## 4. Joint map to 1,000 km without repeated routes (2026-12-08)

Code: [plan1000.py](../scripts/baseline_scale/plan1000.py) (unique routes, plan), [fullscale.py](../scripts/baseline_scale/fullscale.py)
(`BS_PLAN=plan_1000.json`: parts and runs), [av2.py](../scripts/baseline_scale/av2.py),
[av2parts.py](../scripts/baseline_scale/av2parts.py), [av2_all.sh](../scripts/baseline_scale/av2_all.sh) (Argoverse 2).
Plan: `data/work/demos/baseline_scale/plan_1000.json`.

### 4.1 Unique routes on disk

Rule: the sequences of one site (one ground-truth frame) are taken in name order, their 2 m keyframes in time order; a
keyframe is new road when no kept keyframe of the same site lies within 10 m in the horizontal plane (any heading;
keyframes of the same sequence within the last 30 m of path do not count, so a loop of the same drive does). Unique km
= path length of the new keyframes. Sites: MulRan one per place (DCC, KAIST, Riverside), NCLT one, Boreas one (one ENU
frame), Wild-Places one per forest, Spires one per development site, DigiForests one per plot. **KITTI: each drive is
its own site** (each has its own frame); overlaps between different KITTI drives are not seen, so the KITTI unique km is
an upper bound.

| Data set | Sequences | Total km | Unique km | Unique share |
|---|---|---|---|---|
| KITTI 00-21 (upper bound) | 22 | 44.3 | 40.4 | 91% |
| MulRan | 9 | 53.2 | 11.8 | 22% |
| NCLT | 10 | 55.4 | 5.7 | 10% |
| Boreas | 13 | 251.0 | 120.7 | 48% |
| Wild-Places | 8 | 32.7 | 9.4 | 29% |
| Oxford Spires (development sites) | 9 | 4.5 | 1.2 | 28% |
| DigiForests | 13 | 6.1 | 1.9 | 31% |
| All | 84 | 447.1 | 191.0 | 43% |

Answer to the user's question: the 441 km of section 1 held about 191 km of unique road; the rest are repeated
sessions of the same routes (Boreas: 9 more drives of the 8 km route and the third 57 km drive of 2025; MulRan, NCLT,
Wild-Places, DigiForests: several sessions per place). Boreas 2022-08-05 counts as 7.2 km of new road (its route does
not meet the 2020-2021 route within 10 m). Per sequence: `data/work/demos/baseline_scale/runs/unique_routes.json`.

### 4.2 Plan (plan_1000.json)

- A query set gets no part of its own place: kitti00 no KITTI drive, dcc02 no DCC session, nclt0204 no NCLT session.
- Parts: the unique keyframes of a sequence (kind `unique`; file of frames `unique/<data>_<seq>_unique.npz`), their
  mirror image (`mirrored`: scans and poses mirrored y -> -y), the repeated keyframes of a sequence (`repeated`,
  flagged), Argoverse 2 batches (`new`). Each part has its own yaw and place (shelf packing, 5 km gaps). Each step is
  the step before plus more parts.
- Steps 10, 30, 100 km: unique real roads only. Step 316 km: all unique real roads, then their mirror images, then
  repeated drives where the plan needs more.

| Query set | 10 / 30 / 100 km | 316 km: unique / mirrored / repeated km |
|---|---|---|
| kitti00 | unique only | 150.5 / 150.5 / 15.0 |
| dcc02 | unique only | 188.4 / 127.6 / 0 |
| nclt0204 | unique only | 185.2 / 130.8 / 0 |

### 4.3 Argoverse 2 (new unique road)

- Source: Argoverse 2 LiDAR dataset, open S3 bucket `s3://argoverse/datasets/av2/lidar/`, read by anonymous HTTPS GET
  (plain client name, no registration). Licence: CC BY-NC-SA 4.0. 20,000 logs indexed (train, val, test; 0 failures).
- Selection: logs in name order; per city (city frame) the 10 m rule against the kept keyframes of the other logs; a
  log is taken when at least 80% of its 2 m keyframes are new road, and only its new keyframes are used. 2,253 logs,
  350.1 km: PIT 61.7, MIA 85.1, DTW 64.5, ATX 64.7, WDC 32.9, PAO 41.1 km; 39 sequences of about 10 km
  (`data/work/demos/baseline_scale/av2/select.json` holds the log list). Sweeps that the bucket does not hold (HTTP 404)
  are dropped (`av2/dropped.txt`).
- Scan: the sweep of both 32-beam scanners (ego frame) shifted to the up-lidar position of the log (translation only;
  z up, origin at the sensor); points beyond 2 m. Measured ground height: -1.98 m (median over 20 sweeps of ATX-000 of
  the most frequent z within 3-15 m; KITTI: -1.73 m).
- Our front-end: U with the NCLT sensor values (`ours_u_nclt` of configs/lidar_benchmarks/unified.toml: objects with
  min_points 4, link_slope 0.04, ground_cell 1.0, plus top-view corners). Reason: the NCLT values were set for a
  32-beam scanner (HDL-32E); each Argoverse 2 scanner has 32 beams, and the car values (64 beams) need denser rings. No
  value was set on Argoverse 2 data. The top view of this front-end runs on the GPU (shared lock).
- Batches: per sequence, download the sweeps of its keyframes (48 streams, about 27 MB/s), write the parts (Scan
  Context and BEVPlace++ global descriptors, each with its mirror image; our landmarks), check, delete the raw sweeps.
- BEVPlace++ local features of the new parts are not stored (a full store needs about 96 MB per km); the run computes
  them on demand for the entries that are a first candidate (the same answers as a full store).

### 4.4 Results to 316 km (plan_1000; runs 2026-12-08 17:20-19:17)

Same method of run as section 1.3 (`BS_PLAN=plan_1000.json`, outputs `runs1000/`, tables `report1000.md`). Steps own,
10, 30, 100, 316 km; the steps 10-100 hold unique real roads only. BEVPlace++ runs under the exclusive GPU lock
(times valid); Scan Context on the processor. Found / near / wrong at the frozen thresholds; D = answers in a
distractor part; X = out-of-map answers (the step without the own map).

| Method, query set | Own map: found / near / wrong | 316 km: found / near / wrong | D / X at every step | R@1 own -> 316 km | Best distractor score (true median) / threshold | Retrieval ms own -> 316 km |
|---|---|---|---|---|---|---|
| BEVPlace++, kitti00 | 510 / 0 / 0 | 510 / 0 / 0 | 0 / 0 | 100.0 -> 100.0 | 18 inliers (184) / 66 | 0.16 -> 1.15 |
| BEVPlace++, dcc02 | 202 / 492 / 0 | 202 / 492 / 0 | 0 / 0 | 71.3 -> 71.2 | 30 (192) / 58 | 0.18 -> 1.21 |
| BEVPlace++, nclt0204 | 824 / 5 / 0 | 824 / 5 / 0 | 0 / 0 | 95.8 -> 95.8 | 17 (77) / 28 | 0.21 -> 1.29 |
| Scan Context, kitti00 | 361 / 0 / 0 | 361 / 0 / 0 | 0 / 0 | 98.0 -> 98.0 | 0.643 (0.916) / 0.886 | 0.08 -> 3.6 |
| Scan Context, dcc02 | 140 / 437 / 0 | 131 / 437 / 0 | 0 / 0 | 72.2 -> 68.5 | 0.785 (0.898) / 0.840 | 0.14 -> 5.1 |
| Scan Context, nclt0204 | 0 (threshold 1.0) | 0 | 0 / 0 | 72.1 -> 67.6 | 0.921 (0.807) / 1.0 | 0.25 -> 5.4 |

- BEVPlace++ is flat on unique roads to 316 km as on the repeated 441 km map of section 1: the same answers, no
  answer in a distractor part, no out-of-map answer; the best distractor stays at 26-61% of the threshold.
- Scan Context keeps 0 wrong and 0 out-of-map answers at its frozen thresholds; its first candidate is a distractor
  more often (dcc02: 91 positives at 316 km; nclt0204: 152).
- Full chain per query (median, exclusive lock, BEVPlace++): descriptor 12.6-18.1 ms (top view, network, key points),
  retrieval 1.2-1.3 ms at 316 km, pose (RANSAC of the local features) 0.7-0.8 ms.

EgoNN to 316 km (released weights; global descriptor search by brute-force L2 on the processor, local features on
the GPU; exclusive lock):

| Query set | Own map: found / near / wrong | 316 km: found / near / wrong | D / X at every step | R@1 own -> 316 km | Best distractor inliers (true median) / threshold | Retrieval ms own -> 316 km |
|---|---|---|---|---|---|---|
| kitti00 | 501 / 0 / 0 | 501 / 0 / 0 | 0 / 0 | 99.0 -> 99.0 | 38 (107) / 75 | 0.2 -> 18 |
| dcc02 | 57 / 149 / 0 | 57 / 149 / 0 | 0 / 0 | 71.6 -> 71.6 | 26 (91) / 99 | 0.4 -> 75 |
| nclt0204 | 358 / 5 / 0 | 358 / 5 / 0 | 0 / 0 | 93.1 -> 93.1 | 51 (73) / 77 | 0.8 -> 23 |

EgoNN is flat too. On NCLT its best distractor (51 inliers, a Spires view) comes close to the median of the true
candidate (73) but stays below the threshold. Its retrieval time grows linearly on the processor (18-75 ms at 316 km).

### 4.5 Results at 1,000 km (runs 2026-12-09 01:33-02:45)

Composition of the step (km; `plan_1000.json`, `km_by_kind`):

| Query set | Unique on disk | Mirrored (disk) | Argoverse 2 new | Argoverse 2 mirrored | Repeated (flagged) | Entries |
|---|---|---|---|---|---|---|
| kitti00 | 150.5 | 150.5 | 353.9 | 330.1 | 15.0 | 384,174 |
| dcc02 | 188.4 | 183.4 | 353.9 | 274.3 | 0 | 390,504 |
| nclt0204 | 185.2 | 161.6 | 353.9 | 299.3 | 0 | 397,749 |

Real roads are 504-542 km of each step (unique on disk + Argoverse 2); the rest are their mirror images. Only kitti00
holds repeated drives (15.0 km of Boreas, the same cut as at 316 km).

| Method, query set | Own map: found / near / wrong | 1,000 km: found / near / wrong | D / X | R@1 own -> 1,000 km | Best distractor (true median) / threshold | Retrieval ms own -> 1,000 km |
|---|---|---|---|---|---|---|
| BEVPlace++, kitti00 | 510 / 0 / 0 | 510 / 0 / 0 | 0 / 0 | 100.0 -> 100.0 | 22 inliers (184) / 66 | 0.16 -> 4.3 |
| BEVPlace++, dcc02 | 202 / 492 / 0 | 202 / 492 / 0 | 0 / 0 | 71.3 -> 71.2 | 30 (192) / 58 | 0.18 -> 4.0 |
| BEVPlace++, nclt0204 | 824 / 5 / 0 | 823 / 5 / 0 | 0 / 0 | 95.8 -> 95.8 | 15 (77) / 28 | 0.22 -> 4.1 |
| Scan Context, kitti00 | 361 / 0 / 0 | 361 / 0 / 0 | 0 / 0 | 98.0 -> 98.0 | 0.710 (0.916) / 0.886 | 0.07 -> 17 |
| Scan Context, dcc02 | 140 / 437 / 0 | 130 / 434 / 0 | 0 / 0 | 72.2 -> 66.1 | 0.773 (0.898) / 0.840 | 0.13 -> 22 |
| Scan Context, nclt0204 | 0 (threshold 1.0) | 0 | 0 / 0 | 72.1 -> 59.7 | 0.921 (0.807) / 1.0 | 0.21 -> 21 |
| EgoNN (to 316 km only) | section 4.4 | | | | | |

- **BEVPlace++ does not deteriorate up to 1,000 km**: the same found / near / wrong as on its own map (one loss of
  824 on NCLT), no answer in a distractor part and no out-of-map answer at any step; the first candidate is a
  distractor for 0-7 positives. The best distractor reaches 15-30 inliers against thresholds of 28-66. Its first
  candidates in Argoverse 2 parts needed the local features of 446 (kitti00), 95 (dcc02) and the nclt0204 entries,
  computed on demand from the sweeps (same answers as a full store).
- Scan Context keeps 0 wrong and 0 out-of-map answers; its first-candidate recall falls by 6-12 points at 1,000 km
  (the best distractor of NCLT is more similar than the true place, 0.92 against 0.81), and DCC loses 10 answers.
- Full chain per query, BEVPlace++ (median, exclusive lock): descriptor 12.6-16.6 ms, retrieval 4.0-4.3 ms at 1,000
  km (float16 GEMV over about 390,000 entries, then the float32 re-rank of 32), pose 0.7-0.8 ms. GPU table 6.3-6.6
  GB; peak GPU memory 6.6-6.9 GB.
- Host memory: the table is read by chunks with the page cache dropped after each chunk (commit ffbffd1); the
  runs peak at 4.9 / 4.6 / 5.4 GB host memory (kitti00 / dcc02 / nclt0204; 10 GB rule). The first kitti00 and dcc02
  runs (old loader) counted the page cache of the table (12.1 and 16.7 GB resident); the runs again with the chunked
  loader give the same answers in every query (tables above).

### 4.6 Storage of the map (dcc02 plan; bytes of the stored parts, `storage.py`)

| Method, what is stored | 100 km | 316 km | 1,000 km |
|---|---|---|---|
| Ours: landmarks (13 B) + observations (4 B) + map-null thresholds (24 B per map) | 0.12 GB | 0.31 GB | 1.24 GB |
| BEVPlace++ global descriptors, float32 on disk | 1.34 GB | 3.61 GB | 12.8 GB |
| BEVPlace++ table on the GPU, float16 | 0.67 GB | 1.81 GB | 6.40 GB |
| BEVPlace++ local features (key points, float16 descriptors) | 10.7 GB | 28.8 GB | 102 GB (full store; 32.5 GB stored, Argoverse 2 on demand) |
| Scan Context, float32 on disk / float64 and ring key in memory | 0.20 / 0.40 GB | 0.53 / 1.08 GB | 1.87 / 3.81 GB |
| EgoNN global / local features (float32) | 0.04 / 2.75 GB | 0.11 / 7.39 GB | 0.40 / 26.2 GB (not built) |

Entries per km: about 390 at 1,000 km (one per 2 m of road, own map one per 1 m). BEVPlace++ needs about 96-103 MB per
km in full (global 33 KB and local features about 260-300 KB per entry); ours needs about 1.2 MB per km. The GPU
table of ours at 1,000 km (quota 256, no stored descriptors): 4.6 GB (scaling agent, docs/scale_lookup.md section 13).

## 5. MulRan Sejong as a test set (2026-12-09; each design run once, nothing tuned)

Data and protocol: docs/benchmark_datasets.md (update 2026-12-09). Map Sejong01, queries Sejong02 (MulRan across
sessions, the pair of EgoNN, BEVPlace++ and Scan Context++), one query per 1 m of travel: 18,235 queries, 16,899 of
them with a Sejong01 map entry within 5 m. Control: every 10th Sejong02 query against the control map DCC01 (1,824
queries) and every 10th DCC02 query against the Sejong01 map (322 queries); every answer there is a control answer.
Runner `xs.py` (runs in `data/work/demos/lidar_benchmarks/mulran_xs/runs/<method>/Sejong02_own*.jsonl`, the standard
layout; ours in 4 query chunks `_c<i>of4`). Scripts: `scripts/baseline_scale/sejong_runs.sh`, `sejong_rerun.sh`,
`sejong_eval.py`; results `data/work/demos/baseline_scale/sejong/sejong.json`.

- Ours: the final design (docs/map_null.md section 13, `ours_uf`, finer index with 256 entries per sub-cell) and the
  accumulation form (section 15, `ours_ufa`), MulRan (car) sensor values; thresholds from the map: map-only
  statistics of the Sejong01 map with the same engine (`map_null.py accstep --mode final`, `final_accr`; single scan
  20 views minimum, accumulation 100 views and window exclusion). Control against DCC01: the DCC01 statistics.
- Baselines: frozen MulRan multi-session thresholds (`mulran_xs/thresholds.json`: BEVPlace++ 58 inliers, EgoNN 99,
  Scan Context 0.840, BTC 0.778). **EgoNN's released weights were trained on Sejong** (all of it except the test
  region); its numbers are not a held-out test. STD: not run (below).
- Loop closure inside the sequences: not a useful test. Only 255 of 17,536 (Sejong01) and 253 of 18,235 (Sejong02)
  queries have an earlier pass more than 90 s before within 3 m; the drives do not revisit.

**Form (a)**, papers' rule (16,899 positives): true by place (5 m) / by pose (2 m, 5 deg) (answers on positives, of
them beyond 5 m); R100 (a) %. **Form (b)**, all 18,235 queries: found / near / wrong (beyond 15 m), control answers;
R100 (b) %. Time: median full chain per query (scan to answer), 400 evenly spread queries, exclusive GPU lock.

| Method | Form (a) | R100 (a) | Form (b) found / near / wrong | Control answers | R100 (b) | ms per query |
|---|---|---|---|---|---|---|
| **Ours, accumulation (final design + map rule)** | 11,366 / 10,406 (11,473, 107) | 5.2 | **10,413** / 2,107 / **0** | 0 of 2,146 | 75.1 | 29.4 |
| Ours, single scan (final design + map rule) | 10,419 / 9,577 (10,544, 125) | 1.8 | 9,579 / 1,942 / **0** | 0 of 2,146 | 78.6 | 6.4 |
| BEVPlace++ | 10,418 / 9,561 (11,036, 618) | 1.1 | 9,561 / 2,124 / **464** | 0 of 2,146 | 12.1 | 13.5 |
| Scan Context | 7,727 / 7,085 (7,910, 183) | 0.1 | 7,085 / 1,538 / **157** | 0 of 2,146 | 0.3 | 4.8 |
| EgoNN (trained on Sejong) | 2,292 / 2,014 (2,308, 16) | 1.0 | 2,014 / 655 / **4** | 0 of 2,146 | 2.5 | 50.9 |
| BTC (key frames) | 2,234 / 1,929 (2,292, 58) | 0.2 | 1,929 / 821 / **31** | 0 of 2,146 | 0.1 | 211 |
| STD (key frames) | not run: the Sejong01 map does not fit the 10 GB rule (killed with 17,536 key frames at 1 m and again with 8,768 at 2 m; the control run against DCC01 ran: 1,444 pose estimates of 1,824 queries, none above its frozen threshold 0.829, largest score 0.696: 0 control answers) | | | | | |

- False answers (wrong places + control answers): ours 0 (both forms), BEVPlace++ 464, Scan Context 157, BTC 31,
  EgoNN 4. (Corrected 2026-12-09: an earlier version of this line counted the 1,444 pose estimates of STD's control
  run as control answers; none of them is above STD's frozen threshold.)
- Ours finds the most (accumulation 10,413, single scan 9,579 against 9,561 for BEVPlace++) and is the only method
  without a false answer. R100 (a) is low for every method: answers 5-15 m off (the "near" answers, as on DCC and
  Riverside, docs/unified_method.md) count as false in form (a).
- **Degeneracy, in numbers.** Landmarks per scan of ours (median, 10% / 90%): Sejong02 216 (88 / 329), DCC02 400 (279 /
  549), Riverside02 312 (73 / 430). Sejong has about half the landmarks of DCC. The route figure shows where each
  method answers: the open arc in the north (x about 1,800-2,800 m, y about 7,000 m) gives no answer for ours and
  for most baselines; BEVPlace++ answers on part of it with a few wrong places. Its wrong places: 278 on the eastern
  straight (x about 5,000 m, y 3,300-5,600 m), 164 on the south-western straight (x below 0, y below 1,300 m), 22
  elsewhere; Scan Context 108 / 48 / 1, BTC 7 / 24 / 0, EgoNN 4 / 0 / 0. On the stretches of these two
  straights with BEVPlace++'s wrong places (eastern: 1,019 queries; south-western: 507) ours answers 333 and 26
  queries with a single scan (322 and 26 found, 0 wrong; accumulation 440 and 78 answers, 0 wrong), BEVPlace++ 998
  and 484 (484 and 282 found, 278 and 161 wrong). The near answers of every method cluster on the western section (x below -800 m, y 1,900-5,600 m:
  ours 1,421 of 1,942, accumulation 1,555 of 2,107, BEVPlace++ 1,235 of 2,124), with a median pose error of 4.4-5.7 m
  for every method (as on DCC and Riverside; the cause was not examined). EgoNN, Scan Context and BTC leave long
  parts of the route without an answer.

![Sejong02 route by result](figures/sejong_route.png)

**With the conventions of the other test sets** (docs/map_null.md section 13.1: both control sets count as false
answers in the sweep, ties form one step; `sejong_eval.py`, key `page` of sejong.json; the row frame is
`sejong_eval.frame`, used by `scripts/viz/ablations_pr.py sejong`): R100 (b) accumulation 75.1, single scan 78.5,
BEVPlace++ 11.9, EgoNN 2.3, Scan Context 0.3, BTC 0.1; R100 (a) 5.2 / 1.8 / 1.1 / 0.9 / 0.1 / 0.2. The counts do not
change. The accumulation row finds more at its own thresholds (10,413 against 9,579) and has the lower R100 (b):
its first false answer in the sweep comes earlier. Sejong is not part of `Mulran.XS_TEST`: the stored tables of
MulRan across sessions (DCC, Riverside) do not change.
