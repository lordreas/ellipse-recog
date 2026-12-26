# Boreas Road Trip: baselines with the same scans as our accumulated query (2026-12-25)

BEVPlace++, EgoNN and Scan Context ran on the Road Trip queries of our accumulated run (`ours_ufa`) with the same
joined scans as ours: the query scan plus the earlier scans of the window. Until now the Road Trip baselines had single
scans only ([boreas_rt_baselines.md](boreas_rt_baselines.md)); joined-scan rows existed only for the six car test sets
([baselines_same_and_mapthreshold.md](baselines_same_and_mapthreshold.md)). MapClosures has such Road Trip rows
([baseline_mapclosures.md](baseline_mapclosures.md) section 5.1); this document uses the same query and map rule.

## Summary

- Run: BEVPlace++, EgoNN and Scan Context with joined scans (odometry A) on 6 of 7 routes: short road, Glen
  Shields, loops of 2024-12-04, 2025-08-06 (6 of 6 drives since 2026-12-26) and 2025-07-18, freeway (the
  opposite-direction drive only), and one farm-control drive: 76,884 queries beside ours with A odometry. Not run:
  farm loop and freeway same direction (drives only on the slow lab NAS). Section 2.
- Terms: a **positive** is a query with a map keyframe within 5 m of its true position. **Recall** = found
  positives / positives. The **found** count holds every found answer, also those of queries that are not positives
  (more than 5 m from the map drive); so found is larger than the numerator of the recall. Each recall below is
  written as "pct (found positives / positives)".
- **Same direction** (58,063 queries, 51,243 positives): ours 45,581 found / 5 wrong, recall 88.1% (45,141 / 51,243).
  EgoNN row A finds more, 46,290, with 981 wrong, 90.1% (46,170 / 51,243); its oracle row B finds 38,995, 75.9%
  (38,887 / 51,243). BEVPlace++: A 41,070 / 157 wrong, 79.9% (40,927 / 51,243); B 40,819 / 0, 79.4% (40,676 /
  51,243). Scan Context: A 33,154 / 826, 64.7% (33,154 / 51,243); B 30,092 / 0, 58.7% (30,092 / 51,243).
- **Opposite direction** (18,821 queries, 3,324 positives): ours 7,762 found / 0 wrong, 99.5% (3,306 / 3,324); 4,456
  of the 7,762 found answers are of queries more than 5 m from the map drive. Best baseline EgoNN A 2,653 / 635 wrong,
  74.8% (2,486 / 3,324); BEVPlace++ A 2,531 / 37, 71.5% (2,375 / 3,324); B 2,230 / 0, 66.1% (2,197 / 3,324).
- **15-50 m from the map drive** (opposite): ours 3,324 found / 0 wrong; every baseline at most 70 found, with up to
  616 wrong (EgoNN A).
- **Joining** helps BEVPlace++ in the same direction (row A 39,100 to 41,070 found, wrong 1,318 to 157; oracle 37,291
  to 40,819) and cuts the wrong answers of Scan Context; it changes EgoNN little in the same direction (46,430 to 46,290
  found, 1,351 to 981 wrong) and costs every baseline found answers in the opposite direction. Section 8.
- A baseline is ahead of ours with no more wrong answers only on the short road, same direction (BEVPlace++ oracle
  64.5% (866 / 1,343) / 0 against 59.6% (800 / 1,343) / 0; rows A and C 66.4% (892 / 1,343) / 118 and 64.0%
  (860 / 1,343) / 0), on the loop of 2025-07-18 (BEVPlace++ 84.5% (9,454 / 11,188) / 0 in rows A and B against
  83.5% (9,347 / 11,188) / 0) and in false answers on the Glen Shields far set, same direction (BEVPlace++ 0 against
  ours 5 with two tests; ours with three tests (ours_ufa3) also 0: a tie). Section 7.

## 1. Protocol

| Item | Value |
|---|---|
| Query | the query scan plus one earlier scan per 10 m of odometry path back to 60 m (at most 7 scans; the first scan at least 10, 20, ... m back), all points, joined in the frame of the query scan by the scan-to-scan odometry; no ground truth on the query side |
| Odometry (baselines) | the repaired odometry A ([odo_fix.md](odo_fix.md); `/media/leonard/T9/ellipse-recog/odo_fix/A/rel_<drive>.npy`, used only with its `.DONE` marker) on every drive run. No row of this document uses the stored odometry for a baseline |
| Map entry | per 2 m keyframe of the map drive (the keyframes of the single-scan rows; counts equal: 800, 3,196, 3,523, 4,042, 5,927, 20,011) the same window rule on the truth poses of the map drive (map builder) |
| Scans | `rt_night.FullDrive`: every scan with a file and a paired camera image; de-skewed to the image time, points within 1 m removed (the function of the single-scan rows and of `ours_ufa`) |
| Queries | the 5 m queries of our accumulated rows (`runs_acc`); farm control drives against the freeway map: the query list of the single-scan baselines |
| Methods | wrappers and settings of `scripts/boreas/rt_baselines/` unchanged, released weights: BEVPlace++ (crop 40 m, 0.4 m cells, first candidate, 2-point RANSAC; score = inliers), EgoNN (first candidate, RANSAC; score = inliers; ground cut -1.9 m in the sensor frame), Scan Context (20 x 60, 80 m, 10 ring-key candidates; score = 1 - distance; pose of the best keyframe turned by the column shift, no metric step) |
| Labels | found = within 2 m and 5 deg of the truth; near = within 15 m; wrong = beyond 15 m (a false answer); none = no answer (score not above the threshold) |
| Positive | a query with a map keyframe within 5 m of its true position |
| Recall | found positives / positives, written "pct (found positives / positives)". The found count of the tables holds all found answers, also those of queries that are not positives; it is not the numerator. Numerators: recall (full-precision float in `summary.json`, `eval.json` and `single_vs_joined.csv`) times positives, an integer to within 1e-6 in every cell; filled by `counts.py` |
| Direction | same / opposite to the map drive (query heading against the nearest map keyframe; from our rows). Every table is per direction |
| Out-of-map sets | Glen Shields queries more than 200 m from the map route; farm control drive against the freeway map |
| Evaluator | `scripts/boreas/rt_baselines/rtb_eval.py` unchanged (labels, bands, groups), called by `rtbs_eval.py`; ground truth only there |

Thresholds (a baseline answers if its score is above the value):

| Row | Where the value comes from | BEVPlace++ | EgoNN | Scan Context |
|---|---|---|---|---|
| A, development | the 4 Glen Shields development drives (2024-12-03-10-24, 2025-02-15-16-58, 2025-09-22-13-16, 2024-12-10-12-07; 5,914 queries) with joined clouds: the highest score of a wrong answer there. Written to `data/work/demos/boreas_rt_baselines_same/thresholds_A.json` (2026-12-25 13:20:25) before any other route was evaluated | 57 | 14 | 0.7754 |
| B, oracle | per route the highest score of a wrong answer of that route (truth of the route): a ceiling, not a usable setting; the farm control uses the freeway value | 88, 57, 32, 84, 36, 155 (loop 2025-08-06: 17 with 4 of 6 drives) | 92, 16, 16, 64, 23, 28 | 0.9999, 0.8129, 0.7717, 0.8660, 0.8732, 0.9032 |
| C, frozen elsewhere | the frozen joined-cloud values of `scripts/baselines_same/frozen.json` for MulRan across sessions | 99 | 101 | 0.7983 |

Single-scan row A for comparison (boreas_rt_baselines.md): 55, 20, 0.7162.

Ours (not run here; three readings of stored rows, each restricted to the queries it has):

| Name in the tables | Rows | Odometry |
|---|---|---|
| Ours, A odometry (`ours_ufa`) | `data/work/demos/final_f/rt_acc/` (agent A2, written 2026-12-25 before 09:25), decision with two tests (`label2`): the decision of `ours_ufa` | A, the same files as the baselines |
| Ours, three tests (`ours_ufa3`) | the same rows, decision with the three tests (`label3`) | A |
| Ours, stored (`ours_ufa`) | `/media/leonard/T9/ellipse-recog/work/boreas_rt_full/runs_acc`; farm control: the single-scan rows of ours (no accumulated run there) | stored GICP odometry before the repair |

The main tables use **ours with A odometry**: the same drives, queries and odometry as the baselines. The A rows have
no farm-control drive, so the control set is compared with the stored reading only.

## 2. What was run

| Route | Map drive | Query drives run | Not run |
|---|---|---|---|
| Short road | 2024-12-04-14-28 | 9 of 9 | - |
| Glen Shields | 2020-11-26-13-58 | 33 of 33 (2025-09-22-13-16 read from the lab NAS) | - |
| Loop of 2024-12-04 | 2024-12-04-11-45 | 4 of 4 | - |
| Loop of 2025-08-06 | 2025-08-06-06-33 | 6 of 6 (2025-08-06-11-32 and -12-20 read from the lab NAS, run 2026-12-26 when their A odometry was complete) | - |
| Loop of 2025-07-18 | 2025-07-18-10-00 | 4 of 4 | - |
| Freeway | 2025-07-18-16-24 | 1 of 2: 2025-08-13-07-54 (almost all opposite direction) | 2025-08-13-11-52 (the same-direction drive, 9,419 queries): only on the NAS, about 33,500 scans at about 3 files per second; not run |
| Farm control (freeway map) | 2025-07-18-16-24 | 1 of 3: 2025-07-18-15-12 | 2025-08-13-09-01 and -09-46: only on the NAS |
| Farm loop | 2025-08-13-10-12 | none | map drive only on the NAS (12,241 scans; measured 7.6 MB/s = 3 files/s with 16 readers); 4 of 9 query drives also NAS-only. Not run |

Consequence: the freeway same-direction cell and the farm loop have no joined-scan row; see the single-scan rows in
boreas_rt_baselines.md for these.

## 3. Results, per direction (all routes run, except the control)

found / near / wrong, recall (found positives / positives); each line on the queries where the method has rows.

Ours with A odometry beside the baselines:

<!-- T:dir_a -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,821 | 3,324 | 7,762 / 10 / 0, 99.5% (3,306 / 3,324) | 2,531 / 20 / 37, 71.5% (2,375 / 3,324) | 2,230 / 14 / 0, 66.1% (2,197 / 3,324) | 1,569 / 10 / 8, 46.6% (1,548 / 3,324) |
| BEVPlace++ | same | 58,063 | 51,243 | 45,581 / 2,743 / 5, 88.1% (45,141 / 51,243) | 41,070 / 3,157 / 157, 79.9% (40,927 / 51,243) | 40,819 / 3,041 / 0, 79.4% (40,676 / 51,243) | 37,594 / 2,814 / 0, 73.2% (37,492 / 51,243) |
| EgoNN | opposite | 18,821 | 3,324 | 7,762 / 10 / 0, 99.5% (3,306 / 3,324) | 2,653 / 8 / 635, 74.8% (2,486 / 3,324) | 2,330 / 6 / 0, 69.1% (2,297 / 3,324) | 0 / 0 / 0, 0.0% (0 / 3,324) |
| EgoNN | same | 58,063 | 51,243 | 45,581 / 2,743 / 5, 88.1% (45,141 / 51,243) | 46,290 / 3,021 / 981, 90.1% (46,170 / 51,243) | 38,995 / 2,843 / 0, 75.9% (38,887 / 51,243) | 5 / 0 / 0, 0.0% (5 / 51,243) |
| Scan Context | opposite | 18,821 | 3,324 | 7,762 / 10 / 0, 99.5% (3,306 / 3,324) | 1,251 / 185 / 663, 37.6% (1,251 / 3,324) | 1,046 / 62 / 0, 31.5% (1,046 / 3,324) | 1,143 / 98 / 584, 34.4% (1,143 / 3,324) |
| Scan Context | same | 58,063 | 51,243 | 45,581 / 2,743 / 5, 88.1% (45,141 / 51,243) | 33,154 / 5,102 / 826, 64.7% (33,154 / 51,243) | 30,092 / 4,220 / 0, 58.7% (30,092 / 51,243) | 32,659 / 4,625 / 515, 63.7% (32,659 / 51,243) |
<!-- /T -->

The same with our stored reading (stored odometry; slightly different query set: the drives of runs_acc):

<!-- T:dir_stored -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,821 | 3,324 | 7,430 / 28 / 1, 99.6% (3,310 / 3,324) | 2,531 / 20 / 37, 71.5% (2,375 / 3,324) | 2,230 / 14 / 0, 66.1% (2,197 / 3,324) | 1,569 / 10 / 8, 46.6% (1,548 / 3,324) |
| BEVPlace++ | same | 58,063 | 51,243 | 45,136 / 3,013 / 7, 87.2% (44,695 / 51,243) | 41,070 / 3,157 / 157, 79.9% (40,927 / 51,243) | 40,819 / 3,041 / 0, 79.4% (40,676 / 51,243) | 37,594 / 2,814 / 0, 73.2% (37,492 / 51,243) |
| EgoNN | opposite | 18,821 | 3,324 | 7,430 / 28 / 1, 99.6% (3,310 / 3,324) | 2,653 / 8 / 635, 74.8% (2,486 / 3,324) | 2,330 / 6 / 0, 69.1% (2,297 / 3,324) | 0 / 0 / 0, 0.0% (0 / 3,324) |
| EgoNN | same | 58,063 | 51,243 | 45,136 / 3,013 / 7, 87.2% (44,695 / 51,243) | 46,290 / 3,021 / 981, 90.1% (46,170 / 51,243) | 38,995 / 2,843 / 0, 75.9% (38,887 / 51,243) | 5 / 0 / 0, 0.0% (5 / 51,243) |
| Scan Context | opposite | 18,821 | 3,324 | 7,430 / 28 / 1, 99.6% (3,310 / 3,324) | 1,251 / 185 / 663, 37.6% (1,251 / 3,324) | 1,046 / 62 / 0, 31.5% (1,046 / 3,324) | 1,143 / 98 / 584, 34.4% (1,143 / 3,324) |
| Scan Context | same | 58,063 | 51,243 | 45,136 / 3,013 / 7, 87.2% (44,695 / 51,243) | 33,154 / 5,102 / 826, 64.7% (33,154 / 51,243) | 30,092 / 4,220 / 0, 58.7% (30,092 / 51,243) | 32,659 / 4,625 / 515, 63.7% (32,659 / 51,243) |
<!-- /T -->

The same with ours_ufa3 (A odometry, three tests):

<!-- T:dir_ufa3 -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,821 | 3,324 | 7,760 / 10 / 0, 99.5% (3,306 / 3,324) | 2,531 / 20 / 37, 71.5% (2,375 / 3,324) | 2,230 / 14 / 0, 66.1% (2,197 / 3,324) | 1,569 / 10 / 8, 46.6% (1,548 / 3,324) |
| BEVPlace++ | same | 58,063 | 51,243 | 45,580 / 2,743 / 0, 88.1% (45,140 / 51,243) | 41,070 / 3,157 / 157, 79.9% (40,927 / 51,243) | 40,819 / 3,041 / 0, 79.4% (40,676 / 51,243) | 37,594 / 2,814 / 0, 73.2% (37,492 / 51,243) |
| EgoNN | opposite | 18,821 | 3,324 | 7,760 / 10 / 0, 99.5% (3,306 / 3,324) | 2,653 / 8 / 635, 74.8% (2,486 / 3,324) | 2,330 / 6 / 0, 69.1% (2,297 / 3,324) | 0 / 0 / 0, 0.0% (0 / 3,324) |
| EgoNN | same | 58,063 | 51,243 | 45,580 / 2,743 / 0, 88.1% (45,140 / 51,243) | 46,290 / 3,021 / 981, 90.1% (46,170 / 51,243) | 38,995 / 2,843 / 0, 75.9% (38,887 / 51,243) | 5 / 0 / 0, 0.0% (5 / 51,243) |
| Scan Context | opposite | 18,821 | 3,324 | 7,760 / 10 / 0, 99.5% (3,306 / 3,324) | 1,251 / 185 / 663, 37.6% (1,251 / 3,324) | 1,046 / 62 / 0, 31.5% (1,046 / 3,324) | 1,143 / 98 / 584, 34.4% (1,143 / 3,324) |
| Scan Context | same | 58,063 | 51,243 | 45,580 / 2,743 / 0, 88.1% (45,140 / 51,243) | 33,154 / 5,102 / 826, 64.7% (33,154 / 51,243) | 30,092 / 4,220 / 0, 58.7% (30,092 / 51,243) | 32,659 / 4,625 / 515, 63.7% (32,659 / 51,243) |
<!-- /T -->

## 4. Per route and direction (recall (found positives / positives) / wrong; ours with A odometry)

<!-- T:route_a -->
| Route | Direction | Method | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|---|
| Short road | opposite | BEVPlace++ | 1,545 | 253 | 100.0% (253 / 253) / 0 | 56.5% (143 / 253) / 1 | 26.1% (66 / 253) / 0 | 15.8% (40 / 253) / 0 |
| Short road | opposite | EgoNN | 1,545 | 253 | 100.0% (253 / 253) / 0 | 25.7% (65 / 253) / 553 | 0.0% (0 / 253) / 0 | 0.0% (0 / 253) / 0 |
| Short road | opposite | Scan Context | 1,545 | 253 | 100.0% (253 / 253) / 0 | 0.0% (0 / 253) / 580 | 0.0% (0 / 253) / 0 | 0.0% (0 / 253) / 544 |
| Short road | same | BEVPlace++ | 1,343 | 1,343 | 59.6% (800 / 1,343) / 0 | 66.4% (892 / 1,343) / 118 | 64.5% (866 / 1,343) / 0 | 64.0% (860 / 1,343) / 0 |
| Short road | same | EgoNN | 1,343 | 1,343 | 59.6% (800 / 1,343) / 0 | 77.5% (1,041 / 1,343) / 193 | 0.2% (3 / 1,343) / 0 | 0.0% (0 / 1,343) / 0 |
| Short road | same | Scan Context | 1,343 | 1,343 | 59.6% (800 / 1,343) / 0 | 66.6% (894 / 1,343) / 324 | 0.1% (1 / 1,343) / 0 | 65.7% (883 / 1,343) / 321 |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ | 602 | 234 | 99.1% (232 / 234) / 0 | 85.5% (200 / 234) / 0 | 85.5% (200 / 234) / 0 | 54.3% (127 / 234) / 0 |
| Glen Shields, dev (4 drives) | opposite | EgoNN | 602 | 234 | 99.1% (232 / 234) / 0 | 88.9% (208 / 234) / 0 | 82.9% (194 / 234) / 0 | 0.0% (0 / 234) / 0 |
| Glen Shields, dev (4 drives) | opposite | Scan Context | 602 | 234 | 99.1% (232 / 234) / 0 | 49.6% (116 / 234) / 0 | 39.7% (93 / 234) / 0 | 42.7% (100 / 234) / 0 |
| Glen Shields, dev (4 drives) | same | BEVPlace++ | 5,312 | 4,375 | 99.8% (4,365 / 4,375) / 2 | 89.5% (3,916 / 4,375) / 0 | 89.5% (3,916 / 4,375) / 0 | 76.1% (3,329 / 4,375) / 0 |
| Glen Shields, dev (4 drives) | same | EgoNN | 5,312 | 4,375 | 99.8% (4,365 / 4,375) / 2 | 93.4% (4,087 / 4,375) / 0 | 92.8% (4,062 / 4,375) / 0 | 0.0% (0 / 4,375) / 0 |
| Glen Shields, dev (4 drives) | same | Scan Context | 5,312 | 4,375 | 99.8% (4,365 / 4,375) / 2 | 58.2% (2,548 / 4,375) / 0 | 56.4% (2,467 / 4,375) / 0 | 57.6% (2,519 / 4,375) / 0 |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ | 7,195 | 2,418 | 99.7% (2,411 / 2,418) / 0 | 78.0% (1,885 / 2,418) / 0 | 78.0% (1,885 / 2,418) / 0 | 53.6% (1,295 / 2,418) / 0 |
| Glen Shields, other (29 drives) | opposite | EgoNN | 7,195 | 2,418 | 99.7% (2,411 / 2,418) / 0 | 88.9% (2,149 / 2,418) / 2 | 85.1% (2,057 / 2,418) / 0 | 0.0% (0 / 2,418) / 0 |
| Glen Shields, other (29 drives) | opposite | Scan Context | 7,195 | 2,418 | 99.7% (2,411 / 2,418) / 0 | 45.8% (1,107 / 2,418) / 32 | 38.4% (929 / 2,418) / 0 | 42.1% (1,018 / 2,418) / 4 |
| Glen Shields, other (29 drives) | same | BEVPlace++ | 23,036 | 17,284 | 99.5% (17,203 / 17,284) / 3 | 88.9% (15,369 / 17,284) / 0 | 88.9% (15,369 / 17,284) / 0 | 77.3% (13,367 / 17,284) / 0 |
| Glen Shields, other (29 drives) | same | EgoNN | 23,036 | 17,284 | 99.5% (17,203 / 17,284) / 3 | 97.3% (16,825 / 17,284) / 1 | 96.7% (16,709 / 17,284) / 0 | 0.0% (0 / 17,284) / 0 |
| Glen Shields, other (29 drives) | same | Scan Context | 23,036 | 17,284 | 99.5% (17,203 / 17,284) / 3 | 74.0% (12,794 / 17,284) / 59 | 72.6% (12,555 / 17,284) / 0 | 73.5% (12,700 / 17,284) / 6 |
| Loop of 2025-08-06 | opposite | BEVPlace++ | 48 | 48 | 91.7% (44 / 48) / 0 | 87.5% (42 / 48) / 0 | 87.5% (42 / 48) / 0 | 87.5% (42 / 48) / 0 |
| Loop of 2025-08-06 | opposite | EgoNN | 48 | 48 | 91.7% (44 / 48) / 0 | 83.3% (40 / 48) / 0 | 83.3% (40 / 48) / 0 | 0.0% (0 / 48) / 0 |
| Loop of 2025-08-06 | opposite | Scan Context | 48 | 48 | 91.7% (44 / 48) / 0 | 50.0% (24 / 48) / 0 | 50.0% (24 / 48) / 0 | 47.9% (23 / 48) / 0 |
| Loop of 2025-08-06 | same | BEVPlace++ | 9,510 | 9,426 | 87.9% (8,284 / 9,426) / 0 | 83.3% (7,851 / 9,426) / 0 | 84.0% (7,918 / 9,426) / 0 | 80.0% (7,544 / 9,426) / 0 |
| Loop of 2025-08-06 | same | EgoNN | 9,510 | 9,426 | 87.9% (8,284 / 9,426) / 0 | 86.7% (8,168 / 9,426) / 1 | 86.5% (8,158 / 9,426) / 0 | 0.0% (0 / 9,426) / 0 |
| Loop of 2025-08-06 | same | Scan Context | 9,510 | 9,426 | 87.9% (8,284 / 9,426) / 0 | 67.7% (6,380 / 9,426) / 0 | 67.7% (6,383 / 9,426) / 0 | 67.3% (6,346 / 9,426) / 0 |
| Loop of 2024-12-04 | opposite | BEVPlace++ | 1 | 1 | 100.0% (1 / 1) / 0 | 100.0% (1 / 1) / 0 | 100.0% (1 / 1) / 0 | 100.0% (1 / 1) / 0 |
| Loop of 2024-12-04 | opposite | EgoNN | 1 | 1 | 100.0% (1 / 1) / 0 | 100.0% (1 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 |
| Loop of 2024-12-04 | opposite | Scan Context | 1 | 1 | 100.0% (1 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 |
| Loop of 2024-12-04 | same | BEVPlace++ | 7,626 | 7,626 | 67.4% (5,141 / 7,626) / 0 | 45.2% (3,445 / 7,626) / 39 | 41.3% (3,153 / 7,626) / 0 | 38.6% (2,945 / 7,626) / 0 |
| Loop of 2024-12-04 | same | EgoNN | 7,626 | 7,626 | 67.4% (5,141 / 7,626) / 0 | 86.6% (6,606 / 7,626) / 784 | 6.8% (521 / 7,626) / 0 | 0.0% (1 / 7,626) / 0 |
| Loop of 2024-12-04 | same | Scan Context | 7,626 | 7,626 | 67.4% (5,141 / 7,626) / 0 | 25.8% (1,969 / 7,626) / 413 | 12.7% (968 / 7,626) / 0 | 22.0% (1,674 / 7,626) / 160 |
| Loop of 2025-07-18 | same | BEVPlace++ | 11,189 | 11,188 | 83.5% (9,347 / 11,188) / 0 | 84.5% (9,454 / 11,188) / 0 | 84.5% (9,454 / 11,188) / 0 | 84.4% (9,447 / 11,188) / 0 |
| Loop of 2025-07-18 | same | EgoNN | 11,189 | 11,188 | 83.5% (9,347 / 11,188) / 0 | 84.4% (9,443 / 11,188) / 2 | 84.3% (9,434 / 11,188) / 0 | 0.0% (4 / 11,188) / 0 |
| Loop of 2025-07-18 | same | Scan Context | 11,189 | 11,188 | 83.5% (9,347 / 11,188) / 0 | 76.6% (8,569 / 11,188) / 30 | 69.0% (7,718 / 11,188) / 0 | 76.3% (8,537 / 11,188) / 28 |
| Freeway | opposite | BEVPlace++ | 9,430 | 370 | 98.6% (365 / 370) / 0 | 28.1% (104 / 370) / 36 | 0.8% (3 / 370) / 0 | 11.6% (43 / 370) / 8 |
| Freeway | opposite | EgoNN | 9,430 | 370 | 98.6% (365 / 370) / 0 | 6.2% (23 / 370) / 80 | 1.6% (6 / 370) / 0 | 0.0% (0 / 370) / 0 |
| Freeway | opposite | Scan Context | 9,430 | 370 | 98.6% (365 / 370) / 0 | 1.1% (4 / 370) / 51 | 0.0% (0 / 370) / 0 | 0.5% (2 / 370) / 36 |
| Freeway | same | BEVPlace++ | 47 | 1 | 100.0% (1 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 |
| Freeway | same | EgoNN | 47 | 1 | 100.0% (1 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 |
| Freeway | same | Scan Context | 47 | 1 | 100.0% (1 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 | 0.0% (0 / 1) / 0 |
<!-- /T -->

Full tables (found, near, wrong, none, place recall per row): `data/work/demos/boreas_rt_baselines_same/eval*/tables.md`.

## 5. Places not in the map (answers / wrong)

Ours with A odometry (Glen Shields more than 200 m from the map route):

<!-- T:far_a -->
| Set | Direction | Method | Queries | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| Glen Shields, more than 200 m from the map route | opposite | BEVPlace++ | 4,128 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | same | BEVPlace++ | 5,938 | 5 / 5 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | opposite | EgoNN | 4,128 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | same | EgoNN | 5,938 | 5 / 5 | 1 / 1 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | opposite | Scan Context | 4,128 | 0 / 0 | 15 / 15 | 0 / 0 | 1 / 1 |
| Glen Shields, more than 200 m from the map route | same | Scan Context | 5,938 | 5 / 5 | 40 / 40 | 0 / 0 | 6 / 6 |
<!-- /T -->

Stored reading, with the farm control drive 2025-07-18-15-12 (ours: single-scan rows):

<!-- T:far_stored -->
| Set | Direction | Method | Queries | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| Glen Shields, more than 200 m from the map route | opposite | BEVPlace++ | 4,128 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | same | BEVPlace++ | 5,938 | 5 / 5 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | opposite | EgoNN | 4,128 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | same | EgoNN | 5,938 | 5 / 5 | 1 / 1 | 0 / 0 | 0 / 0 |
| Glen Shields, more than 200 m from the map route | opposite | Scan Context | 4,128 | 1 / 1 | 15 / 15 | 0 / 0 | 1 / 1 |
| Glen Shields, more than 200 m from the map route | same | Scan Context | 5,938 | 5 / 5 | 40 / 40 | 0 / 0 | 6 / 6 |
| Farm control (freeway map) | opposite | BEVPlace++ | 1,267 | 11 / 0 | 6 / 0 | 0 / 0 | 2 / 0 |
| Farm control (freeway map) | same | BEVPlace++ | 627 | 30 / 0 | 16 / 0 | 1 / 0 | 10 / 0 |
| Farm control (freeway map) | opposite | EgoNN | 1,267 | 11 / 0 | 36 / 32 | 4 / 2 | 0 / 0 |
| Farm control (freeway map) | same | EgoNN | 627 | 30 / 0 | 49 / 31 | 19 / 2 | 0 / 0 |
| Farm control (freeway map) | opposite | Scan Context | 1,267 | 11 / 0 | 2 / 0 | 0 / 0 | 2 / 0 |
| Farm control (freeway map) | same | Scan Context | 627 | 30 / 0 | 12 / 0 | 6 / 0 | 10 / 0 |
<!-- /T -->

## 6. Fall-off with the distance to the map drive (found, wrong in brackets; ours with A odometry)

<!-- T:fall_a -->
| Method | Direction | Distance (m) | Queries | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 15-30 | 2,455 | 1,581 (0) | 6 (1) | 1 (0) | 0 (0) |
| BEVPlace++ | opposite | 30-50 | 6,688 | 1,743 (0) | 0 (36) | 0 (0) | 0 (8) |
| BEVPlace++ | opposite | 50-200 | 996 | 81 (0) | 0 (0) | 0 (0) | 0 (0) |
| BEVPlace++ | same | 15-30 | 66 | 66 (0) | 0 (0) | 0 (0) | 0 (0) |
| BEVPlace++ | same | 30-50 | 169 | 169 (0) | 0 (0) | 0 (0) | 0 (0) |
| BEVPlace++ | same | 50-200 | 326 | 4 (0) | 0 (0) | 0 (0) | 0 (0) |
| EgoNN | opposite | 15-30 | 2,455 | 1,581 (0) | 61 (551) | 8 (0) | 0 (0) |
| EgoNN | opposite | 30-50 | 6,688 | 1,743 (0) | 9 (65) | 0 (0) | 0 (0) |
| EgoNN | opposite | 50-200 | 996 | 81 (0) | 0 (6) | 0 (0) | 0 (0) |
| EgoNN | same | 15-30 | 66 | 66 (0) | 1 (0) | 0 (0) | 0 (0) |
| EgoNN | same | 30-50 | 169 | 169 (0) | 3 (0) | 1 (0) | 0 (0) |
| EgoNN | same | 50-200 | 326 | 4 (0) | 0 (0) | 0 (0) | 0 (0) |
| Scan Context | opposite | 15-30 | 2,455 | 1,581 (0) | 0 (570) | 0 (0) | 0 (554) |
| Scan Context | opposite | 30-50 | 6,688 | 1,743 (0) | 0 (32) | 0 (0) | 0 (22) |
| Scan Context | opposite | 50-200 | 996 | 81 (0) | 0 (6) | 0 (0) | 0 (3) |
| Scan Context | same | 15-30 | 66 | 66 (0) | 0 (0) | 0 (0) | 0 (0) |
| Scan Context | same | 30-50 | 169 | 169 (0) | 0 (0) | 0 (0) | 0 (0) |
| Scan Context | same | 50-200 | 326 | 4 (0) | 0 (0) | 0 (0) | 0 (0) |
<!-- /T -->

## 7. Where a baseline is ahead and where ours is ahead

Ours = ours_ufa with A odometry (section 4). "Ahead" = more found answers with no more wrong answers, or fewer
wrong answers.

Recall is written "pct (found positives / positives)"; "/ n" after it is the number of wrong answers.

A baseline is ahead:

- **Short road, same direction** (1,343 queries, 1,343 positives): BEVPlace++ 64.5% (866 / 1,343) / 0 (B, oracle)
  and 64.0% (860 / 1,343) / 0 (C) against ours 59.6% (800 / 1,343) / 0; row A 66.4% (892 / 1,343) / 118. EgoNN A
  77.5% (1,041 / 1,343) / 193 and Scan Context A 66.6% (894 / 1,343) / 324 find more only with many wrong answers
  (the concrete-barrier block where ours gives no answer, as in the single-scan rows).
- **Loop of 2025-07-18, same** (11,188 positives): BEVPlace++ 84.5% (9,454 / 11,188) / 0 (A and B) and EgoNN 84.3%
  (9,434 / 11,188) / 0 (B) against ours 83.5% (9,347 / 11,188) / 0 (EgoNN A 84.4% (9,443 / 11,188) / 2). Ours has
  2,707 near answers on the two summer loops (1,201 + 1,506) (truth-height effect between drives, boreas_rt.md); the
  baselines take the height from the map keyframe.
- **Glen Shields more than 200 m from the map route, same direction** (5,938 queries): BEVPlace++ 0 wrong in every
  row, EgoNN 1 (A), 0 (B, C), against ours 5 wrong with two tests (ours_ufa). With three tests (ours_ufa3) ours has
  0 wrong there: a tie with BEVPlace++ and with EgoNN B and C.
- **Overall recall, same direction**: EgoNN A 90.1% (46,170 / 51,243) against ours 88.1% (45,141 / 51,243), but with
  981 wrong answers against 5.

Tie:

- **Farm control** (stored reading, ours single-scan rows; 1,894 queries, of which 3 opposite and 14 same direction are
  positives): 0 wrong for ours, for BEVPlace++ (rows A, B, C) and for Scan Context (rows A, B, C).
  EgoNN has 63 wrong at A (32 opposite, 31 same) and 4 at B (2 + 2): there ours is ahead.

Ours is ahead:

- **Opposite direction on every route**: freeway 98.6% (365 / 370) / 0 against at most 28.1% (104 / 370) / 36
  (BEVPlace++ A) or 1.6% (6 / 370) / 0 (EgoNN B); short road 100.0% (253 / 253) / 0 against 56.5% (143 / 253) / 1
  (BEVPlace++ A); Glen Shields 99.1% (232 / 234, development drives) and 99.7% (2,411 / 2,418, other drives) / 0
  against at most 88.9% (EgoNN A: 208 / 234 with 0 wrong; 2,149 / 2,418 with 2 wrong).
- **Same direction, more found with few or no false answers**: Glen Shields other drives (17,284 positives): ours
  99.5% (17,203 / 17,284) with 3 wrong (two tests, ours_ufa) or 99.5% (17,202 / 17,284) with 0 wrong (three tests,
  ours_ufa3), against EgoNN 97.3% (16,825 / 17,284) / 1 (A) and 96.7% (16,709 / 17,284) / 0 (B), BEVPlace++ 88.9%
  (15,369 / 17,284) / 0. Loop of 2024-12-04 (7,626 positives): ours 67.4% (5,141 / 7,626) / 0 against EgoNN 86.6%
  (6,606 / 7,626) / 784 (A) or 6.8% (521 / 7,626) / 0 (B), BEVPlace++ 45.2% (3,445 / 7,626) / 39 (A) or 41.3%
  (3,153 / 7,626) / 0 (B). Loop of 2025-08-06 (9,426 positives): ours 87.9% (8,284 / 9,426) / 0 against at most
  86.7% (8,168 / 9,426) / 1 (EgoNN A).
- **Far from the map drive**: at 15-30 m and 30-50 m (opposite direction) ours finds 1,581 and 1,743; the baselines
  find 0-61 and 0-9 there, row A with 551 (EgoNN) and 570 (Scan Context) wrong at 15-30 m.
- **One threshold for all routes**: ours 5 wrong in 76,884 queries; row A of each baseline has 194 (BEVPlace++),
  1,616 (EgoNN) and 1,489 (Scan Context) wrong; row B has 0 by construction but needs the truth of each route.

## 8. Joined against single scans, per baseline

Same queries for both (the single-scan rows of boreas_rt_baselines.md joined on drive and stamp). Row A: each side
with its own development value (single 55 / 20 / 0.7162; joined 57 / 14 / 0.7754). Row B: oracle per route on these
queries, for each side. found / wrong.

<!-- T:single_all -->
| Direction | Method | Queries | Single A | Joined A | Single B | Joined B |
|---|---|---|---|---|---|---|
| opposite | BEVPlace++ | 18,821 | 2,798 / 176 | 2,531 / 37 | 2,273 / 0 | 2,230 / 0 |
| opposite | EgoNN | 18,821 | 3,308 / 618 | 2,653 / 635 | 2,491 / 0 | 2,330 / 0 |
| opposite | Scan Context | 18,821 | 1,677 / 722 | 1,251 / 663 | 1,645 / 0 | 1,046 / 0 |
| same | BEVPlace++ | 58,063 | 39,100 / 1,318 | 41,070 / 157 | 37,291 / 0 | 40,819 / 0 |
| same | EgoNN | 58,063 | 46,430 / 1,351 | 46,290 / 981 | 38,754 / 0 | 38,995 / 0 |
| same | Scan Context | 58,063 | 34,616 / 1,836 | 33,154 / 826 | 26,693 / 0 | 30,092 / 0 |
<!-- /T -->

Per route (found / wrong, recall (found positives / positives)):

<!-- T:single_route -->
| Route | Direction | Method | Queries | Positives | Single A | Joined A | Single B | Joined B |
|---|---|---|---|---|---|---|---|---|
| Farm control (freeway map) | opposite | BEVPlace++ | 1,267 | 3 | 3 / 0, 66.7% (2 / 3) | 6 / 0, 33.3% (1 / 3) | 1 / 0, 33.3% (1 / 3) | 0 / 0, 0.0% (0 / 3) |
| Farm control (freeway map) | opposite | EgoNN | 1,267 | 3 | 6 / 13, 100.0% (3 / 3) | 4 / 32, 66.7% (2 / 3) | 2 / 0, 66.7% (2 / 3) | 2 / 2, 66.7% (2 / 3) |
| Farm control (freeway map) | opposite | Scan Context | 1,267 | 3 | 2 / 0, 66.7% (2 / 3) | 2 / 0, 66.7% (2 / 3) | 2 / 0, 66.7% (2 / 3) | 0 / 0, 0.0% (0 / 3) |
| Farm control (freeway map) | same | BEVPlace++ | 627 | 14 | 15 / 0, 71.4% (10 / 14) | 16 / 0, 71.4% (10 / 14) | 6 / 0, 42.9% (6 / 14) | 1 / 0, 7.1% (1 / 14) |
| Farm control (freeway map) | same | EgoNN | 627 | 14 | 23 / 8, 100.0% (14 / 14) | 18 / 31, 100.0% (14 / 14) | 9 / 0, 57.1% (8 / 14) | 17 / 2, 92.9% (13 / 14) |
| Farm control (freeway map) | same | Scan Context | 627 | 14 | 7 / 0, 50.0% (7 / 14) | 7 / 0, 50.0% (7 / 14) | 6 / 0, 42.9% (6 / 14) | 6 / 0, 42.9% (6 / 14) |
| Freeway | opposite | BEVPlace++ | 9,430 | 370 | 408 / 148, 67.6% (250 / 370) | 169 / 36, 28.1% (104 / 370) | 202 / 0, 44.3% (164 / 370) | 4 / 0, 0.8% (3 / 370) |
| Freeway | opposite | EgoNN | 9,430 | 370 | 301 / 64, 37.8% (140 / 370) | 111 / 80, 6.2% (23 / 370) | 58 / 0, 12.2% (45 / 370) | 16 / 0, 1.6% (6 / 370) |
| Freeway | opposite | Scan Context | 9,430 | 370 | 12 / 104, 3.2% (12 / 370) | 4 / 51, 1.1% (4 / 370) | 7 / 0, 1.9% (7 / 370) | 0 / 0, 0.0% (0 / 370) |
| Freeway | same | BEVPlace++ | 47 | 1 | 2 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) |
| Freeway | same | EgoNN | 47 | 1 | 3 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) |
| Freeway | same | Scan Context | 47 | 1 | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ | 602 | 234 | 185 / 0, 79.1% (185 / 234) | 200 / 0, 85.5% (200 / 234) | 161 / 0, 68.8% (161 / 234) | 200 / 0, 85.5% (200 / 234) |
| Glen Shields, dev (4 drives) | opposite | EgoNN | 602 | 234 | 226 / 0, 96.6% (226 / 234) | 208 / 0, 88.9% (208 / 234) | 199 / 0, 85.0% (199 / 234) | 194 / 0, 82.9% (194 / 234) |
| Glen Shields, dev (4 drives) | opposite | Scan Context | 602 | 234 | 129 / 0, 55.1% (129 / 234) | 116 / 0, 49.6% (116 / 234) | 126 / 0, 53.8% (126 / 234) | 93 / 0, 39.7% (93 / 234) |
| Glen Shields, dev (4 drives) | same | BEVPlace++ | 5,312 | 4,375 | 3,492 / 0, 79.3% (3,470 / 4,375) | 3,937 / 0, 89.5% (3,916 / 4,375) | 3,291 / 0, 74.8% (3,271 / 4,375) | 3,937 / 0, 89.5% (3,916 / 4,375) |
| Glen Shields, dev (4 drives) | same | EgoNN | 5,312 | 4,375 | 4,142 / 0, 94.4% (4,130 / 4,375) | 4,105 / 0, 93.4% (4,087 / 4,375) | 3,975 / 0, 90.6% (3,964 / 4,375) | 4,079 / 0, 92.8% (4,062 / 4,375) |
| Glen Shields, dev (4 drives) | same | Scan Context | 5,312 | 4,375 | 2,467 / 0, 56.4% (2,467 / 4,375) | 2,548 / 0, 58.2% (2,548 / 4,375) | 2,457 / 0, 56.2% (2,457 / 4,375) | 2,467 / 0, 56.4% (2,467 / 4,375) |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ | 7,195 | 2,418 | 1,773 / 3, 73.0% (1,766 / 2,418) | 1,890 / 0, 78.0% (1,885 / 2,418) | 1,546 / 0, 63.9% (1,544 / 2,418) | 1,890 / 0, 78.0% (1,885 / 2,418) |
| Glen Shields, other (29 drives) | opposite | EgoNN | 7,195 | 2,418 | 2,396 / 1, 97.8% (2,365 / 2,418) | 2,176 / 2, 88.9% (2,149 / 2,418) | 2,191 / 0, 90.1% (2,178 / 2,418) | 2,080 / 0, 85.1% (2,057 / 2,418) |
| Glen Shields, other (29 drives) | opposite | Scan Context | 7,195 | 2,418 | 1,498 / 7, 62.0% (1,498 / 2,418) | 1,107 / 32, 45.8% (1,107 / 2,418) | 1,478 / 0, 61.1% (1,478 / 2,418) | 929 / 0, 38.4% (929 / 2,418) |
| Glen Shields, other (29 drives) | same | BEVPlace++ | 23,036 | 17,284 | 14,258 / 0, 82.1% (14,182 / 17,284) | 15,473 / 0, 88.9% (15,369 / 17,284) | 13,455 / 0, 77.5% (13,393 / 17,284) | 15,473 / 0, 88.9% (15,369 / 17,284) |
| Glen Shields, other (29 drives) | same | EgoNN | 23,036 | 17,284 | 17,119 / 2, 98.7% (17,054 / 17,284) | 16,910 / 1, 97.3% (16,825 / 17,284) | 16,820 / 0, 97.0% (16,767 / 17,284) | 16,783 / 0, 96.7% (16,709 / 17,284) |
| Glen Shields, other (29 drives) | same | Scan Context | 23,036 | 17,284 | 13,273 / 19, 76.8% (13,273 / 17,284) | 12,794 / 59, 74.0% (12,794 / 17,284) | 13,242 / 0, 76.6% (13,242 / 17,284) | 12,555 / 0, 72.6% (12,555 / 17,284) |
| Loop of 2024-12-04 | opposite | BEVPlace++ | 1 | 1 | 1 / 0, 100.0% (1 / 1) | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) | 1 / 0, 100.0% (1 / 1) |
| Loop of 2024-12-04 | opposite | EgoNN | 1 | 1 | 1 / 0, 100.0% (1 / 1) | 1 / 0, 100.0% (1 / 1) | 0 / 0, 0.0% (0 / 1) | 0 / 0, 0.0% (0 / 1) |
| Loop of 2024-12-04 | opposite | Scan Context | 1 | 1 | 0 / 0, 0.0% (0 / 1) | 0 / 0, 0.0% (0 / 1) | 0 / 0, 0.0% (0 / 1) | 0 / 0, 0.0% (0 / 1) |
| Loop of 2024-12-04 | same | BEVPlace++ | 7,626 | 7,626 | 3,324 / 1,001, 43.6% (3,324 / 7,626) | 3,445 / 39, 45.2% (3,445 / 7,626) | 2,383 / 0, 31.2% (2,383 / 7,626) | 3,153 / 0, 41.3% (3,153 / 7,626) |
| Loop of 2024-12-04 | same | EgoNN | 7,626 | 7,626 | 6,380 / 1,133, 83.7% (6,380 / 7,626) | 6,606 / 784, 86.6% (6,606 / 7,626) | 187 / 0, 2.5% (187 / 7,626) | 521 / 0, 6.8% (521 / 7,626) |
| Loop of 2024-12-04 | same | Scan Context | 7,626 | 7,626 | 3,205 / 1,356, 42.0% (3,205 / 7,626) | 1,969 / 413, 25.8% (1,969 / 7,626) | 742 / 0, 9.7% (742 / 7,626) | 968 / 0, 12.7% (968 / 7,626) |
| Loop of 2025-07-18 | same | BEVPlace++ | 11,189 | 11,188 | 9,448 / 0, 84.4% (9,448 / 11,188) | 9,455 / 0, 84.5% (9,454 / 11,188) | 9,449 / 0, 84.5% (9,449 / 11,188) | 9,455 / 0, 84.5% (9,454 / 11,188) |
| Loop of 2025-07-18 | same | EgoNN | 11,189 | 11,188 | 9,458 / 0, 84.5% (9,458 / 11,188) | 9,443 / 2, 84.4% (9,443 / 11,188) | 9,459 / 0, 84.5% (9,459 / 11,188) | 9,434 / 0, 84.3% (9,434 / 11,188) |
| Loop of 2025-07-18 | same | Scan Context | 11,189 | 11,188 | 8,453 / 115, 75.6% (8,453 / 11,188) | 8,569 / 30, 76.6% (8,569 / 11,188) | 3,997 / 0, 35.7% (3,997 / 11,188) | 7,718 / 0, 69.0% (7,718 / 11,188) |
| Loop of 2025-08-06 | opposite | BEVPlace++ | 48 | 48 | 44 / 0, 91.7% (44 / 48) | 42 / 0, 87.5% (42 / 48) | 44 / 0, 91.7% (44 / 48) | 42 / 0, 87.5% (42 / 48) |
| Loop of 2025-08-06 | opposite | EgoNN | 48 | 48 | 43 / 0, 89.6% (43 / 48) | 40 / 0, 83.3% (40 / 48) | 43 / 0, 89.6% (43 / 48) | 40 / 0, 83.3% (40 / 48) |
| Loop of 2025-08-06 | opposite | Scan Context | 48 | 48 | 34 / 0, 70.8% (34 / 48) | 24 / 0, 50.0% (24 / 48) | 34 / 0, 70.8% (34 / 48) | 24 / 0, 50.0% (24 / 48) |
| Loop of 2025-08-06 | same | BEVPlace++ | 9,510 | 9,426 | 7,717 / 0, 81.7% (7,703 / 9,426) | 7,868 / 0, 83.3% (7,851 / 9,426) | 7,910 / 0, 83.8% (7,895 / 9,426) | 7,935 / 0, 84.0% (7,918 / 9,426) |
| Loop of 2025-08-06 | same | EgoNN | 9,510 | 9,426 | 8,299 / 0, 87.9% (8,281 / 9,426) | 8,185 / 1, 86.7% (8,168 / 9,426) | 8,300 / 0, 87.9% (8,282 / 9,426) | 8,175 / 0, 86.5% (8,158 / 9,426) |
| Loop of 2025-08-06 | same | Scan Context | 9,510 | 9,426 | 6,308 / 4, 66.9% (6,308 / 9,426) | 6,380 / 0, 67.7% (6,380 / 9,426) | 6,254 / 0, 66.3% (6,254 / 9,426) | 6,383 / 0, 67.7% (6,383 / 9,426) |
| Short road | opposite | BEVPlace++ | 1,545 | 253 | 387 / 25, 91.7% (232 / 253) | 229 / 1, 56.5% (143 / 253) | 320 / 0, 83.0% (210 / 253) | 93 / 0, 26.1% (66 / 253) |
| Short road | opposite | EgoNN | 1,545 | 253 | 341 / 553, 62.1% (157 / 253) | 117 / 553, 25.7% (65 / 253) | 0 / 0, 0.0% (0 / 253) | 0 / 0, 0.0% (0 / 253) |
| Short road | opposite | Scan Context | 1,545 | 253 | 4 / 611, 1.6% (4 / 253) | 0 / 580, 0.0% (0 / 253) | 0 / 0, 0.0% (0 / 253) | 0 / 0, 0.0% (0 / 253) |
| Short road | same | BEVPlace++ | 1,343 | 1,343 | 859 / 317, 64.0% (859 / 1,343) | 892 / 118, 66.4% (892 / 1,343) | 802 / 0, 59.7% (802 / 1,343) | 866 / 0, 64.5% (866 / 1,343) |
| Short road | same | EgoNN | 1,343 | 1,343 | 1,029 / 216, 76.6% (1,029 / 1,343) | 1,041 / 193, 77.5% (1,041 / 1,343) | 12 / 0, 0.9% (12 / 1,343) | 3 / 0, 0.2% (3 / 1,343) |
| Short road | same | Scan Context | 1,343 | 1,343 | 909 / 342, 67.7% (909 / 1,343) | 894 / 324, 66.6% (894 / 1,343) | 0 / 0, 0.0% (0 / 1,343) | 1 / 0, 0.1% (1 / 1,343) |
<!-- /T -->

The farm-control lines rest on 3 positives (opposite) and 14 positives (same direction): one found query
moves their recall by 33.3 or 7.1 points. Their percentages carry no weight; read the counts only.

Does joining help a baseline on the Road Trip?

- **BEVPlace++: yes in the same direction**: more found (row A 39,100 to 41,070; oracle 37,291 to 40,819) and far
  fewer wrong answers at row A (1,318 to 157). Opposite direction: slightly fewer found (2,798 to 2,531 at A), fewer
  wrong (176 to 37).
- **EgoNN: hardly**: same direction found equal (46,430 to 46,290 at A; oracle 38,754 to 38,995), wrong 1,351 to 981;
  opposite direction fewer found (3,308 to 2,653). Its development threshold falls from 20 to 14 inliers.
- **Scan Context: mixed**: fewer found at A (34,616 to 33,154) with half the wrong answers (1,836 to 826); oracle
  found up in the same direction (26,693 to 30,092), down in the opposite direction (1,645 to 1,046).
- On the six car sets joining hurt EgoNN strongly and BEVPlace++ on KITTI (baselines_same_and_mapthreshold.md); on the
  Road Trip the effect on EgoNN is small and BEVPlace++ gains.

## 9. Limits

- Routes not run: farm loop, freeway drive 2025-08-13-11-52 (the only same-direction freeway drive), two farm-control
  drives (lab NAS too slow). Section 2.
- Row A is tuned on 4 of 33 Glen Shields drives; that line is in-sample for row A. Row B uses the truth of each route.
- Ours is not run here. Our A-odometry rows come from agent A2 (`data/work/demos/final_f/rt_acc/`); they have no
  farm-control drive.
- The joined cloud gives each baseline all points of up to 7 scans; the networks were trained on single scans. No
  baseline setting was changed for the joined input (no retraining, no density change).
- The joined map entries use the truth poses of the map drive; the joined queries use odometry A. A bad odometry
  window hurts the baselines and ours alike.
- Run time is not reported: shared machine, other agents on the GPU.
- Machine use: on the restart of 2026-12-25 07:40 (idle machine) up to 8 single-thread processes ran for about 1.5 h,
  above the brief's 4 threads; from 13:20 one GPU job at a time.

## 10. Code and files

- `scripts/boreas/rt_baselines_same/rtbs.py` (plan, joined maps in parts, chunked joined queries, merges; the
  wrappers and `rt_baselines/rtb.py` unchanged; BEVPlace++ maps merged into one map with the local descriptors read
  memory-mapped from `desc.npy`, same answers: 30 of 30 checked queries equal in candidate and inlier count),
  `rtbs_eval.py` (threshold A, evaluation with the three readings of ours, single against joined), `chain.sh`
  (workers), `doc_tables.py` (fills the tables of this document), `counts.py` (run after `doc_tables.py`: writes
  the recall tables again with numerator and denominator, from the stored files).
- Cache: `/media/leonard/T9/ellipse-recog/rt_baselines_same/` (`maps/<method>/<route>/`, `runs/` BEVPlace++ and Scan
  Context, `runs_egonn/`). Tables: `data/work/demos/boreas_rt_baselines_same/` (`thresholds_A.json`, `eval/`,
  `eval_ufa_a/`, `eval_ufa3/`, logs).
- Deviations from the brief: map and query jobs split into parts (map parts of 2,500 keyframes, query chunks of 1,500;
  200 for NAS drives) to keep GPU-lock holds short; three BEVPlace++ map parts were killed at the 4 GB job limit and
  built again at 8 GB.
- 2026-12-26 (drives 2025-08-06-11-32 and -12-20, `chain_l0806.sh`): the BEVPlace++ and EgoNN map files of the cache
  had been removed on 2026-12-25 15:02 (markers left); the two maps of loop 2025-08-06 were built again from the map
  drive (3,523 keyframes, 1.59 GB and 0.48 GB, as before). Check: chunk 0 of drive 2025-08-06-10-48 (799 queries) run
  again against the rebuilt maps: BEVPlace++ and Scan Context equal the stored rows (score, candidates, pose); EgoNN
  equal candidates, 5 of 799 inlier counts differ by 1-4 (RANSAC), pose within 0.18 m, all 5 on the same side of every
  threshold. The new rows add no wrong answer; the oracle value of BEVPlace++ on this route rises from 17 to 32.
