# Baselines with the same scans as ours, and our threshold rule on the baselines' scores (2026-12-23)

Two control experiments on the LiDAR baselines of the six car test sets (docs/lidar_benchmarks.md, protocol of the
stored rows; found = within 2 m and 5 deg, wrong = more than 15 m, near = other answers, c = control answers = answers
of a query set against the map of another place). Code: [scripts/baselines_same/](../scripts/baselines_same/).
Outputs: `data/work/demos/baselines_same/` (tables, map statistics, logs) and the stored layout of the baselines (rows
`bevplace_same`, `egonn_same`, `sc_same`); map tables of the joined clouds on the T9 drive
(`/media/leonard/T9/ellipse-recog/baselines_same/desc/`).

## Summary

- **Experiment 1** (same joined clouds as `ours_ufa`, thresholds frozen on development runs with joined clouds,
  each test set once): no baseline beats our accumulation on any of the six sets in found answers, and every
  baseline keeps more false answers. Found over the six sets: ours 51,427 with 1 false answer; BEVPlace++ 43,504
  (native 43,563) with 101 false (native 522); EgoNN 8,262 (native 18,368) with 84 false (native 44); Scan Context
  17,374 (native 15,253) with 767 false (native 307).
- Joining hurts the networks trained on single scans on KITTI (BEVPlace++ -21%, EgoNN -24% found) and EgoNN almost
  everywhere (MulRan across sessions 593 to 3, Sejong 2,014 to 7); it helps BEVPlace++ on MulRan loop closure and
  NCLT and cuts its false answers (464 to 97 on Sejong); it helps Scan Context on MulRan and NCLT but doubles its
  false answers.
- **Experiment 2** (our map-null rule on each baseline's own score, no labelled data): the rule alone does not
  give our false-answer count. With the native rows it gives 42 to 502 false answers per method and score (ours: 1);
  most come from KITTI loop closure, where the growing map holds only a few hundred entries. One case reaches 0 false
  answers: BEVPlace++ inlier count on joined clouds with the tail, but it then finds 13,637 over the six sets against
  our 51,427 (NCLT 669 against 22,105). **Answer: it is the statistic.** The map threshold caps false answers only for
  a pose-checked count, and only at a large loss of found answers; the landmark count is what lets the same rule
  keep both.


## 1. Experiment 1: the baselines with the same scans as `ours_ufa`

### 1.1 Input

- **Query** (no ground truth): the query scan plus one earlier scan per 10 m of path back to 60 m (at most seven
  scans), all points, joined in the frame of the query scan with the stored scan-to-scan GICP odometry: the scans and
  the transforms that `ours_ufa` reads (`same_data_cloud.SameData`, rule of `lc.Accum`; KITTI: `kitti_lc/kf`, MulRan
  loop closure: `mulran_lc/kf`, all other query sets: `<data>_xs/kf`). Ours keeps only the landmarks of these scans
  (at most 2,000); a baseline gets all their points. Check: the joined cloud equals `SameData.query_cloud` bit for bit
  (KITTI 07, frames 500 and 900).
- **Map**: our map entries, one keyframe per 2 m of the map drive, each joined with the same 10 m / 60 m window on the
  map poses of the protocol. The native rows have one single scan per frame (KITTI) or per 1 m (MulRan, NCLT).
- **Method**: unchanged on the joined cloud, released weights, values of the native rows: Scan Context (20 x 60, 80 m,
  10 ring-key candidates; score 1 - distance), BEVPlace++ (crop 40 m, 0.4 m cells, first candidate, 2-point RANSAC;
  score = inliers), EgoNN (ground cut per data set as the native rows: KITTI -1.5 m, MulRan -0.9 m, NCLT -0.1 m;
  first candidate, RANSAC; score = inliers). The query code is that of `lc.Table`; each row also stores the
  similarity of the first candidate (`sim`, experiment 2).
- **Tasks and splits**: those of every stored baseline row (`run_segmap.run_list`): KITTI global localisation (stage
  1) and loop closure, MulRan loop closure, MulRan across sessions, NCLT, MulRan Sejong, with their control runs.
  Loop closure: a query sees the map entries older than its exclusion (KITTI 100 frames, MulRan 90 s).
- **Threshold** per task by the stored rule on the development runs with joined clouds (the largest score of a wrong
  place beyond 15 m or of a control or negative answer; accept above it; Sejong takes the MulRan across-sessions
  value), frozen and committed before the first test run (`scripts/baselines_same/frozen.json`). Each test set once.

### 1.2 Results (form (b), all queries: found / near / wrong, c = control answers; last number R100 (b) %)


| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / 1, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | 10,413 / 2,107 / 0, c 0; 75.1 |
| Ours, single scan (final design) | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 9,579 / 1,942 / 0, c 0; 78.5 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 9,561 / 2,124 / 464, c 0; 11.9 |
| BEVPlace++, same scans as ours_ufa | 1,663 / 4 / 0, c 0; 26.3 | 1,819 / 11 / 0, c 0; 11.2 | 7,254 / 11 / 0, c 0; 36.5 | 2,762 / 2,664 / 2, c 0; 33.7 | 20,511 / 653 / 2, c 0; 72.2 | 9,495 / 2,184 / 97, c 0; 26.8 |
| EgoNN | 1,831 / 14 / 18, c 0; 20.3 | 1,755 / 15 / 20, c 0; 4.2 | 6,973 / 0 / 0, c 0; 34.2 | 593 / 644 / 0, c 0; 8.1 | 5,202 / 79 / 2, c 0; 9.2 | 2,014 / 655 / 4, c 0; 2.3 |
| EgoNN, same scans as ours_ufa | 1,399 / 23 / 29, c 1; 14.1 | 1,394 / 23 / 53, c 0; 1.6 | 2,942 / 2 / 1, c 0; 11.6 | 3 / 0 / 0, c 0; 1.1 | 2,517 / 42 / 0, c 0; 9.8 | 7 / 0 / 0, c 0; 11.4 |
| Scan Context | 1,343 / 33 / 0, c 0; 19.4 | 1,380 / 33 / 13, c 0; 7.1 | 3,988 / 3 / 0, c 0; 24.6 | 1,457 / 1,869 / 137, c 0; 11.4 | 0 / 0 / 0, c 0; 0.0 | 7,085 / 1,538 / 157, c 0; 0.3 |
| Scan Context, same scans as ours_ufa | 986 / 47 / 19, c 0; 4.0 | 1,007 / 47 / 45, c 0; 1.7 | 5,442 / 30 / 0, c 0; 27.4 | 1,649 / 2,326 / 277, c 0; 15.2 | 2,303 / 175 / 16, c 0; 3.0 | 5,987 / 1,661 / 410, c 0; 0.1 |
| SegMap, same scans as ours_ua (docs/baseline_segmap.md 12) | 1,209 / 14 / 54, c 0; 2.8 | 522 / 1 / 10, c 0; 1.1 | 2,846 / 107 / 7, c 0; 5.9 | 19 / 95 / 0, c 0; 0.9 | 15 / 12 / 0, c 0; 0.1 | 33 / 29 / 10, c 0; 0.0 |


Full tables (form (a), papers' rule; form (c), scan overlap): `data/work/demos/baselines_same/tables_same.md`.

### 1.3 What it shows

- No baseline with the same scans beats our accumulation on any set in found answers; the nearest is BEVPlace++
  on NCLT (20,511 against 22,105) and MulRan across sessions (2,762 against 2,861, with 2 false answers).
- **Joining hurts** the networks trained on single scans:
  - EgoNN loses found answers on all six sets; on MulRan across sessions and Sejong it nearly stops answering
    (593 to 3, 2,014 to 7). On the development runs a wrong place scored 101 inliers on MulRan across sessions, so
    the frozen threshold is above almost every right answer. Its false answers on KITTI rise (18 to 30, 20 to 53).
  - BEVPlace++ loses 21% of its found answers on KITTI (2,102 to 1,663; 2,242 to 1,819).
  - Scan Context loses 27% on KITTI and its false answers rise on every set but MulRan loop closure (total 307 to 767).
- Joining helps: BEVPlace++ on MulRan loop closure (+291), NCLT (+639), MulRan across sessions (false 47 to 2) and
  Sejong (false 464 to 97, R100 11.9 to 26.8%); Scan Context on MulRan loop closure (+1,454) and NCLT (0 to 2,303).
- The development thresholds of the joined-cloud rows do not transfer as well as ours: 101 / 84 / 767 false
  answers on the test sets after 0 on the development runs.


## 2. Experiment 2: our way of setting the threshold, applied to each baseline's own score

Question: is our low false-answer count due to the statistic (landmark count and lead) or due to the threshold read
from the map?

### 2.1 Rule (the frozen map-null rule of docs/map_null.md sections 5 and 13, with the baseline's score)

1. Map-only step: every map entry runs as a query against its own map with the method's own search; entries within
   30 m of it are dropped; the best score among the rest is recorded. Two scores where the method has a pose step:
   **similarity** (global descriptor similarity of the first remaining candidate; EgoNN: minus the L2 distance) and
   **inlier count** (the method's RANSAC of the entry against that first candidate, as the method verifies only its
   first candidate). Scan Context: its score (1 - distance over its 10 ring-key candidates). No query, no labelled
   data, no development threshold.
2. Tail above the 90% value: u, sigma = mean excess, m = number of exceedances; P(x) = 0.1 (1 + (x - u) / (m
   sigma))^-m (`map_null.tail_model`, `tail_p`). Accept an answer if P(score) <= 1e-3. Maps with fewer than 20 entries
   give no answer. The scale floor of 0.25 applies to counts only (a similarity has no count unit).
3. **Rank form** (second variant): accept if the share of map entries whose best wrong score is at least the query's
   score is at most 1e-3.
4. Loop closure (growing map), as our block maps: each entry runs once against the map of the first block (100
   frames) that holds it; a query with n allowed entries uses the entries whose block map lies inside its n entries.
5. Applied to the stored native test rows (inlier counts stored; the similarity of the first candidate was not
   stored and was computed again with the same tables, `map_threshold.py simrerun`) and to the rows of experiment 1.
   Ours: the stored rows with the map rule (docs/map_null.md 13.1, 15.1).

### 2.2 Results (form (b): found / near / wrong, c = control answers; last column all false answers)

| Row | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong | False answers |
|---|---|---|---|---|---|---|---|
| Ours, single scan (final design, map rule) | 2,466 / 0 / 0, c 0 | 2,958 / 0 / 0, c 0 | 9,890 / 27 / 1, c 0 | 2,886 / 3,422 / 0, c 0 | 20,858 / 268 / 0, c 0 | 9,579 / 1,942 / 0, c 0 | 1 |
| Ours, accumulation (ours_ufa, map rule) | 2,709 / 14 / 0, c 0 | 3,282 / 15 / 1, c 0 | 10,057 / 121 / 0, c 0 | 2,861 / 3,488 / 0, c 0 | 22,105 / 1,567 / 0, c 0 | 10,413 / 2,107 / 0, c 0 | 1 |
| BEVPlace++, development threshold | 2,102 / 13 / 0, c 0 | 2,242 / 16 / 2, c 0 | 6,963 / 4 / 0, c 0 | 2,823 / 2,586 / 47, c 0 | 19,872 / 355 / 9, c 0 | 9,561 / 2,124 / 464, c 0 | 522 |
| BEVPlace++, map threshold, inlier count, tail | 2,143 / 13 / 0, c 0 | 2,272 / 12 / 39, c 0 | 7,235 / 25 / 2, c 0 | 1,321 / 2,134 / 0, c 0 | 18,242 / 270 / 1, c 0 | 1,634 / 621 / 0, c 0 | 42 |
| BEVPlace++, map threshold, inlier count, rank | 2,165 / 14 / 1, c 0 | 2,306 / 16 / 109, c 0 | 7,375 / 30 / 13, c 0 | 1,549 / 2,206 / 0, c 0 | 18,750 / 292 / 2, c 0 | 3,309 / 907 / 6, c 0 | 131 |
| BEVPlace++, map threshold, similarity, tail | 1,775 / 0 / 1, c 0 | 1,887 / 0 / 81, c 0 | 5,243 / 3 / 13, c 0 | 188 / 1,071 / 0, c 0 | 559 / 49 / 5, c 0 | 0 / 0 / 0, c 0 | 100 |
| BEVPlace++, map threshold, similarity, rank | 2,047 / 13 / 7, c 0 | 2,139 / 13 / 307, c 0 | 6,005 / 9 / 82, c 0 | 429 / 1,365 / 0, c 0 | 1,545 / 79 / 12, c 0 | 10 / 10 / 8, c 0 | 416 |
| EgoNN, development threshold | 1,831 / 14 / 18, c 0 | 1,755 / 15 / 20, c 0 | 6,973 / 0 / 0, c 0 | 593 / 644 / 0, c 0 | 5,202 / 79 / 2, c 0 | 2,014 / 655 / 4, c 0 | 44 |
| EgoNN, map threshold, inlier count, tail | 1,635 / 0 / 0, c 0 | 1,738 / 1 / 99, c 1 | 6,057 / 14 / 4, c 0 | 726 / 1,785 / 4, c 0 | 2,826 / 43 / 1, c 0 | 0 / 0 / 0, c 0 | 109 |
| EgoNN, map threshold, inlier count, rank | 1,858 / 12 / 6, c 3 | 1,953 / 13 / 175, c 1 | 7,076 / 33 / 42, c 0 | 1,055 / 1,946 / 4, c 0 | 7,736 / 160 / 11, c 0 | 2,603 / 775 / 4, c 0 | 246 |
| EgoNN, map threshold, similarity, tail | 1,714 / 14 / 0, c 0 | 1,771 / 15 / 86, c 0 | 5,538 / 1 / 9, c 0 | 595 / 1,441 / 0, c 0 | 189 / 35 / 0, c 0 | 1,100 / 697 / 14, c 0 | 109 |
| EgoNN, map threshold, similarity, rank | 1,762 / 14 / 8, c 2 | 1,848 / 17 / 180, c 1 | 6,564 / 4 / 34, c 0 | 1,358 / 1,720 / 2, c 0 | 737 / 136 / 20, c 0 | 419 / 386 / 6, c 0 | 253 |
| Scan Context, development threshold | 1,343 / 33 / 0, c 0 | 1,380 / 33 / 13, c 0 | 3,988 / 3 / 0, c 0 | 1,457 / 1,869 / 137, c 0 | 0 / 0 / 0, c 0 | 7,085 / 1,538 / 157, c 0 | 307 |
| Scan Context, map threshold, similarity, tail | 1,013 / 2 / 1, c 0 | 867 / 0 / 203, c 0 | 5,579 / 90 / 6, c 0 | 622 / 1,456 / 0, c 0 | 0 / 0 / 0, c 0 | 0 / 0 / 0, c 0 | 210 |
| Scan Context, map threshold, similarity, rank | 1,535 / 35 / 6, c 0 | 1,629 / 33 / 383, c 0 | 6,194 / 259 / 81, c 2 | 1,150 / 1,794 / 1, c 2 | 0 / 0 / 0, c 0 | 438 / 319 / 27, c 0 | 502 |
| BEVPlace++, same scans, development threshold | 1,663 / 4 / 0, c 0 | 1,819 / 11 / 0, c 0 | 7,254 / 11 / 0, c 0 | 2,762 / 2,664 / 2, c 0 | 20,511 / 653 / 2, c 0 | 9,495 / 2,184 / 97, c 0 | 101 |
| BEVPlace++, same scans, map threshold, inlier count, tail | 1,570 / 1 / 0, c 0 | 1,688 / 8 / 0, c 0 | 7,037 / 15 / 0, c 0 | 1,087 / 1,832 / 0, c 0 | 669 / 2 / 0, c 0 | 1,586 / 552 / 0, c 0 | 0 |
| BEVPlace++, same scans, map threshold, inlier count, rank | 1,655 / 2 / 0, c 0 | 1,705 / 7 / 0, c 0 | 7,156 / 18 / 10, c 0 | 2,151 / 2,230 / 0, c 0 | 3,725 / 25 / 0, c 0 | 3,009 / 819 / 0, c 0 | 10 |
| BEVPlace++, same scans, map threshold, similarity, tail | 1,174 / 0 / 0, c 0 | 1,256 / 1 / 36, c 0 | 5,936 / 3 / 47, c 0 | 1,063 / 1,602 / 0, c 0 | 2,311 / 22 / 0, c 0 | 0 / 0 / 0, c 0 | 83 |
| BEVPlace++, same scans, map threshold, similarity, rank | 1,277 / 5 / 1, c 0 | 1,374 / 7 / 206, c 0 | 6,400 / 11 / 134, c 0 | 1,455 / 1,919 / 3, c 0 | 4,930 / 60 / 0, c 0 | 4 / 35 / 0, c 0 | 344 |
| EgoNN, same scans, development threshold | 1,399 / 23 / 29, c 1 | 1,394 / 23 / 53, c 0 | 2,942 / 2 / 1, c 0 | 3 / 0 / 0, c 0 | 2,517 / 42 / 0, c 0 | 7 / 0 / 0, c 0 | 84 |
| EgoNN, same scans, map threshold, inlier count, tail | 1,137 / 0 / 0, c 0 | 1,193 / 0 / 80, c 0 | 5,782 / 4 / 0, c 0 | 663 / 1,593 / 0, c 0 | 6,066 / 135 / 10, c 0 | 0 / 0 / 0, c 0 | 90 |
| EgoNN, same scans, map threshold, inlier count, rank | 1,345 / 20 / 3, c 4 | 1,374 / 19 / 157, c 0 | 5,791 / 6 / 1, c 0 | 675 / 1,667 / 0, c 0 | 6,066 / 135 / 10, c 0 | 0 / 0 / 0, c 0 | 175 |
| EgoNN, same scans, map threshold, similarity, tail | 1,040 / 23 / 17, c 0 | 1,059 / 23 / 14, c 0 | 6,422 / 4 / 0, c 0 | 1,426 / 1,799 / 0, c 0 | 1,286 / 106 / 27, c 0 | 3,925 / 1,256 / 6, c 0 | 64 |
| EgoNN, same scans, map threshold, similarity, rank | 1,093 / 23 / 59, c 3 | 1,107 / 23 / 176, c 0 | 6,428 / 4 / 31, c 0 | 1,588 / 1,908 / 2, c 0 | 738 / 70 / 19, c 0 | 3,012 / 1,129 / 4, c 0 | 294 |
| Scan Context, same scans, development threshold | 986 / 47 / 19, c 0 | 1,007 / 47 / 45, c 0 | 5,442 / 30 / 0, c 0 | 1,649 / 2,326 / 277, c 0 | 2,303 / 175 / 16, c 0 | 5,987 / 1,661 / 410, c 0 | 767 |
| Scan Context, same scans, map threshold, similarity, tail | 884 / 5 / 0, c 0 | 989 / 3 / 64, c 0 | 5,454 / 109 / 0, c 0 | 631 / 1,506 / 0, c 0 | 658 / 40 / 0, c 0 | 0 / 0 / 0, c 0 | 64 |
| Scan Context, same scans, map threshold, similarity, rank | 1,154 / 48 / 2, c 0 | 1,213 / 46 / 338, c 0 | 5,736 / 263 / 68, c 0 | 897 / 1,738 / 0, c 0 | 3,691 / 396 / 63, c 0 | 161 / 129 / 10, c 0 | 481 |

### 2.3 What it shows

- **Native single scans:** under our rule every baseline score gives 42 to 502 false answers (ours: 1). The best
  is BEVPlace++ inlier count with the tail: 42, of them 39 on KITTI loop closure; on the other five sets 3.
- **Same joined clouds:** BEVPlace++ inlier count with the tail gives 0 false answers on all six sets. It finds
  1,570 / 1,688 / 7,037 / 1,087 / 669 / 1,586 against our 2,709 / 3,282 / 10,057 / 2,861 / 22,105 / 10,413. The
  other method-score pairs keep 10 to 481 false answers.
- **Similarity** (no pose step) is worse than the inlier count for BEVPlace++ in every case: the global descriptor
  of a wrong place in the map is often as close as that of the right place.
- **Rank form** accepts more and gives more false answers than the tail in every row (it has no extrapolation:
  a score just above the best wrong score of 1 in 1,000 map entries passes).
- **Loop closure** produces most false answers: the map of a query holds a few hundred entries, so the tail is
  fitted on few values, and a baseline's wrong-place score is close to its right-place score. Ours runs under
  the same block maps with 1 false answer; this experiment does not measure the gap between right and wrong
  scores directly.
- **Answer to the question:** the low false count of ours is due to the statistic. The map threshold applied to
  the baselines' own scores keeps false answers near 0 only for one pose-checked count on joined clouds, and there
  it gives up 73% of our found answers (NCLT 97%).

## 3. Limits

- BTC is not in experiment 2: its stored runner returns only the best candidate, so the best score outside 30 m of
  a map entry cannot be read without a new search. UniLGL is not in experiment 1: it runs at 80-100 ms per query in
  its own environment and was not cheap.
- EgoNN: its inlier count comes from an unseeded Open3D RANSAC. The re-run of the native rows gives the same first
  candidate in 100% of the rows and the same inlier count in 65-77%. Experiment 2 uses the stored counts for
  the inlier score and the re-run only for the similarity (which depends on the candidate only).
- BEVPlace++ re-run: same first candidate and same score in 100% of the rows.
- The map-only step verifies only the first remaining candidate per map entry, as the methods do for a query.
  Taking the best of several candidates would raise the tail and lower both found and false answers.
- The rule's settings (90% start, 1e-3, at least 20 entries, 30 m) were not changed for the baselines; a
  per-method setting would need labelled data, which the rule is meant to avoid.
- The map drive itself revisits places in NCLT and KITTI 00 / 02 / 05 / 08; such revisits more than 30 m apart in
  path order but near in space are dropped by the 30 m position test; places revisited with a large view change
  can still count as wrong in the pool. This holds for ours and the baselines alike.
- The test sets were run once; the joined-cloud thresholds were committed (6d5b8f3d) before the first test run.


## 4. Files and commands

    scripts/baselines_same/chain.sh dev            # development runs and the test map tables (two lanes)
    python scripts/baselines_same/eval_same.py devrule; ... thresholds; ... freeze      # commit before the test
    scripts/baselines_same/chain.sh test           # each test set once
    python scripts/baselines_same/eval_same.py tables
    scripts/baselines_same/chain_map.sh native     # map statistics of the native tables, similarity re-run
    scripts/baselines_same/chain_map.sh same       # map statistics of the joined-cloud tables
    python scripts/baselines_same/map_threshold.py eval

- `same.py` (joined clouds, tables, runs, plans), `eval_same.py`, `map_threshold.py`, `map_threshold_eval.py`.
- Tables: `data/work/demos/baselines_same/tables_same.{md,json}`, `mapthreshold.{md,json}`; development
  `devrule.json`; map statistics `mapstat/<native|same>/<method>/<kind>_<seq>.npz`; similarity re-run `simrerun/`.
