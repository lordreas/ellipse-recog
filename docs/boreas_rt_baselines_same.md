# Boreas Road Trip: baselines with the same scans as our accumulated query (2026-12-25)

BEVPlace++, EgoNN and Scan Context ran on the Road Trip queries of our accumulated run (`ours_ufa`) with the same
joined scans as ours: the query scan plus the earlier scans of the window. Until now the Road Trip baselines had single
scans only ([boreas_rt_baselines.md](boreas_rt_baselines.md)); joined-scan rows existed only for the six car test sets
([baselines_same_and_mapthreshold.md](baselines_same_and_mapthreshold.md)). MapClosures has such Road Trip rows
([baseline_mapclosures.md](baseline_mapclosures.md) section 5.1); this document uses the same query and map rule.

## Summary

- Run: BEVPlace++, EgoNN and Scan Context with joined scans (odometry A) on 6 of 7 routes: short road, Glen
  Shields, loops of 2024-12-04, 2025-08-06 (4 of 6 drives, 2 pending) and 2025-07-18, freeway (the
  opposite-direction drive only), and one farm-control drive: 73,664 queries beside ours with A odometry. Not run:
  farm loop and freeway same direction (drives only on the slow lab NAS). Section 2.
- **Same direction** (54,866 queries, 48,057 positives): ours 42,830 found / 5 wrong (88.2%). EgoNN row A finds more,
  43,591 (90.5%), with 981 wrong; its oracle row B finds 36,301 (75.3%). BEVPlace++: A 38,500 / 157 wrong (79.8%),
  B 38,233 / 0 (79.3%). Scan Context: A 31,023 / 826, B 27,960 / 0.
- **Opposite direction** (18,798 queries, 3,301 positives): ours 7,739 found / 0 wrong (99.5%); best baseline
  EgoNN A 2,632 / 635 wrong (74.7%), BEVPlace++ A 2,509 / 37 (71.3%), B 2,208 / 0 (65.9%).
- **15-50 m from the map drive** (opposite): ours 3,324 found / 0 wrong; every baseline at most 70 found, with up to
  616 wrong (EgoNN A).
- **Joining** helps BEVPlace++ in the same direction (row A 36,560 to 38,500 found, wrong 1,318 to 157; oracle 34,695
  to 38,233) and cuts the wrong answers of Scan Context; it changes EgoNN little in the same direction (43,690 to 43,591
  found, 1,351 to 981 wrong) and costs every baseline found answers in the opposite direction. Section 8.
- A baseline is ahead of ours with no more wrong answers only on the short road, same direction (BEVPlace++ oracle
  64.5% / 0 against 59.6% / 0; rows A and C 66.4% / 118 and 64.0% / 0), on the loop of 2025-07-18 (BEVPlace++
  84.5% / 0 in rows A and B against 83.5% / 0) and in false answers on the Glen Shields far set (BEVPlace++ 0 against
  ours 5). Section 7.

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
| Recall | found among the queries with a map keyframe within 5 m (positives) |
| Direction | same / opposite to the map drive (query heading against the nearest map keyframe; from our rows). Every table is per direction |
| Out-of-map sets | Glen Shields queries more than 200 m from the map route; farm control drive against the freeway map |
| Evaluator | `scripts/boreas/rt_baselines/rtb_eval.py` unchanged (labels, bands, groups), called by `rtbs_eval.py`; ground truth only there |

Thresholds (a baseline answers if its score is above the value):

| Row | Where the value comes from | BEVPlace++ | EgoNN | Scan Context |
|---|---|---|---|---|
| A, development | the 4 Glen Shields development drives (2024-12-03-10-24, 2025-02-15-16-58, 2025-09-22-13-16, 2024-12-10-12-07; 5,914 queries) with joined clouds: the highest score of a wrong answer there. Written to `data/work/demos/boreas_rt_baselines_same/thresholds_A.json` (2026-12-25 13:20:25) before any other route was evaluated | 57 | 14 | 0.7754 |
| B, oracle | per route the highest score of a wrong answer of that route (truth of the route): a ceiling, not a usable setting; the farm control uses the freeway value | 88, 57, 17, 84, 36, 155 | 92, 16, 16, 64, 23, 28 | 0.9999, 0.8129, 0.7717, 0.8660, 0.8732, 0.9032 |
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
| Loop of 2025-08-06 | 2025-08-06-06-33 | 4 of 6 | 2025-08-06-11-32 and -12-20: **pending** (no A odometry with a `.DONE` marker yet; both only on the NAS). Our rows of that route are restricted to the same 4 drives |
| Loop of 2025-07-18 | 2025-07-18-10-00 | 4 of 4 | - |
| Freeway | 2025-07-18-16-24 | 1 of 2: 2025-08-13-07-54 (almost all opposite direction) | 2025-08-13-11-52 (the same-direction drive, 9,419 queries): only on the NAS, about 33,500 scans at about 3 files per second; not run |
| Farm control (freeway map) | 2025-07-18-16-24 | 1 of 3: 2025-07-18-15-12 | 2025-08-13-09-01 and -09-46: only on the NAS |
| Farm loop | 2025-08-13-10-12 | none | map drive only on the NAS (12,241 scans; measured 7.6 MB/s = 3 files/s with 16 readers); 4 of 9 query drives also NAS-only. Not run |

Consequence: the freeway same-direction cell and the farm loop have no joined-scan row; see the single-scan rows in
boreas_rt_baselines.md for these.

## 3. Results, per direction (all routes run, except the control)

found / near / wrong, recall; each line on the queries where the method has rows.

Ours with A odometry beside the baselines:

<!-- T:dir_a -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,798 | 3,301 | 7,739 / 10 / 0, 99.5% | 2,509 / 19 / 37, 71.3% | 2,208 / 13 / 0, 65.9% | 1,547 / 9 / 8, 46.2% |
| BEVPlace++ | same | 54,866 | 48,057 | 42,830 / 2,304 / 5, 88.2% | 38,500 / 2,750 / 157, 79.8% | 38,233 / 2,622 / 0, 79.3% | 35,133 / 2,457 / 0, 72.9% |
| EgoNN | opposite | 18,798 | 3,301 | 7,739 / 10 / 0, 99.5% | 2,632 / 7 / 635, 74.7% | 2,309 / 5 / 0, 68.9% | 0 / 0 / 0, 0.0% |
| EgoNN | same | 54,866 | 48,057 | 42,830 / 2,304 / 5, 88.2% | 43,591 / 2,588 / 981, 90.5% | 36,301 / 2,416 / 0, 75.3% | 5 / 0 / 0, 0.0% |
| Scan Context | opposite | 18,798 | 3,301 | 7,739 / 10 / 0, 99.5% | 1,237 / 177 / 663, 37.5% | 1,032 / 54 / 0, 31.3% | 1,129 / 91 / 584, 34.2% |
| Scan Context | same | 54,866 | 48,057 | 42,830 / 2,304 / 5, 88.2% | 31,023 / 4,436 / 826, 64.6% | 27,960 / 3,545 / 0, 58.2% | 30,539 / 4,028 / 515, 63.5% |
<!-- /T -->

The same with our stored reading (stored odometry; slightly different query set: the drives of runs_acc):

<!-- T:dir_stored -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,798 | 3,301 | 7,407 / 28 / 1, 99.6% | 2,509 / 19 / 37, 71.3% | 2,208 / 13 / 0, 65.9% | 1,547 / 9 / 8, 46.2% |
| BEVPlace++ | same | 54,866 | 48,057 | 42,379 / 2,586 / 7, 87.3% | 38,500 / 2,750 / 157, 79.8% | 38,233 / 2,622 / 0, 79.3% | 35,133 / 2,457 / 0, 72.9% |
| EgoNN | opposite | 18,798 | 3,301 | 7,407 / 28 / 1, 99.6% | 2,632 / 7 / 635, 74.7% | 2,309 / 5 / 0, 68.9% | 0 / 0 / 0, 0.0% |
| EgoNN | same | 54,866 | 48,057 | 42,379 / 2,586 / 7, 87.3% | 43,591 / 2,588 / 981, 90.5% | 36,301 / 2,416 / 0, 75.3% | 5 / 0 / 0, 0.0% |
| Scan Context | opposite | 18,798 | 3,301 | 7,407 / 28 / 1, 99.6% | 1,237 / 177 / 663, 37.5% | 1,032 / 54 / 0, 31.3% | 1,129 / 91 / 584, 34.2% |
| Scan Context | same | 54,866 | 48,057 | 42,379 / 2,586 / 7, 87.3% | 31,023 / 4,436 / 826, 64.6% | 27,960 / 3,545 / 0, 58.2% | 30,539 / 4,028 / 515, 63.5% |
<!-- /T -->

The same with ours_ufa3 (A odometry, three tests):

<!-- T:dir_ufa3 -->
| Method | Direction | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | opposite | 18,798 | 3,301 | 7,737 / 10 / 0, 99.5% | 2,509 / 19 / 37, 71.3% | 2,208 / 13 / 0, 65.9% | 1,547 / 9 / 8, 46.2% |
| BEVPlace++ | same | 54,866 | 48,057 | 42,829 / 2,304 / 0, 88.2% | 38,500 / 2,750 / 157, 79.8% | 38,233 / 2,622 / 0, 79.3% | 35,133 / 2,457 / 0, 72.9% |
| EgoNN | opposite | 18,798 | 3,301 | 7,737 / 10 / 0, 99.5% | 2,632 / 7 / 635, 74.7% | 2,309 / 5 / 0, 68.9% | 0 / 0 / 0, 0.0% |
| EgoNN | same | 54,866 | 48,057 | 42,829 / 2,304 / 0, 88.2% | 43,591 / 2,588 / 981, 90.5% | 36,301 / 2,416 / 0, 75.3% | 5 / 0 / 0, 0.0% |
| Scan Context | opposite | 18,798 | 3,301 | 7,737 / 10 / 0, 99.5% | 1,237 / 177 / 663, 37.5% | 1,032 / 54 / 0, 31.3% | 1,129 / 91 / 584, 34.2% |
| Scan Context | same | 54,866 | 48,057 | 42,829 / 2,304 / 0, 88.2% | 31,023 / 4,436 / 826, 64.6% | 27,960 / 3,545 / 0, 58.2% | 30,539 / 4,028 / 515, 63.5% |
<!-- /T -->

## 4. Per route and direction (recall % / wrong; ours with A odometry)

<!-- T:route_a -->
| Route | Direction | Method | Queries | Positives | Ours | Row A | Row B (oracle) | Row C |
|---|---|---|---|---|---|---|---|---|
| Short road | opposite | BEVPlace++ | 1,545 | 253 | 100.0 / 0 | 56.5 / 1 | 26.1 / 0 | 15.8 / 0 |
| Short road | opposite | EgoNN | 1,545 | 253 | 100.0 / 0 | 25.7 / 553 | 0.0 / 0 | 0.0 / 0 |
| Short road | opposite | Scan Context | 1,545 | 253 | 100.0 / 0 | 0.0 / 580 | 0.0 / 0 | 0.0 / 544 |
| Short road | same | BEVPlace++ | 1,343 | 1,343 | 59.6 / 0 | 66.4 / 118 | 64.5 / 0 | 64.0 / 0 |
| Short road | same | EgoNN | 1,343 | 1,343 | 59.6 / 0 | 77.5 / 193 | 0.2 / 0 | 0.0 / 0 |
| Short road | same | Scan Context | 1,343 | 1,343 | 59.6 / 0 | 66.6 / 324 | 0.1 / 0 | 65.7 / 321 |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ | 602 | 234 | 99.1 / 0 | 85.5 / 0 | 85.5 / 0 | 54.3 / 0 |
| Glen Shields, dev (4 drives) | opposite | EgoNN | 602 | 234 | 99.1 / 0 | 88.9 / 0 | 82.9 / 0 | 0.0 / 0 |
| Glen Shields, dev (4 drives) | opposite | Scan Context | 602 | 234 | 99.1 / 0 | 49.6 / 0 | 39.7 / 0 | 42.7 / 0 |
| Glen Shields, dev (4 drives) | same | BEVPlace++ | 5,312 | 4,375 | 99.8 / 2 | 89.5 / 0 | 89.5 / 0 | 76.1 / 0 |
| Glen Shields, dev (4 drives) | same | EgoNN | 5,312 | 4,375 | 99.8 / 2 | 93.4 / 0 | 92.8 / 0 | 0.0 / 0 |
| Glen Shields, dev (4 drives) | same | Scan Context | 5,312 | 4,375 | 99.8 / 2 | 58.2 / 0 | 56.4 / 0 | 57.6 / 0 |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ | 7,195 | 2,418 | 99.7 / 0 | 78.0 / 0 | 78.0 / 0 | 53.6 / 0 |
| Glen Shields, other (29 drives) | opposite | EgoNN | 7,195 | 2,418 | 99.7 / 0 | 88.9 / 2 | 85.1 / 0 | 0.0 / 0 |
| Glen Shields, other (29 drives) | opposite | Scan Context | 7,195 | 2,418 | 99.7 / 0 | 45.8 / 32 | 38.4 / 0 | 42.1 / 4 |
| Glen Shields, other (29 drives) | same | BEVPlace++ | 23,036 | 17,284 | 99.5 / 3 | 88.9 / 0 | 88.9 / 0 | 77.3 / 0 |
| Glen Shields, other (29 drives) | same | EgoNN | 23,036 | 17,284 | 99.5 / 3 | 97.3 / 1 | 96.7 / 0 | 0.0 / 0 |
| Glen Shields, other (29 drives) | same | Scan Context | 23,036 | 17,284 | 99.5 / 3 | 74.0 / 59 | 72.6 / 0 | 73.5 / 6 |
| Loop of 2025-08-06 | opposite | BEVPlace++ | 25 | 25 | 84.0 / 0 | 80.0 / 0 | 80.0 / 0 | 80.0 / 0 |
| Loop of 2025-08-06 | opposite | EgoNN | 25 | 25 | 84.0 / 0 | 76.0 / 0 | 76.0 / 0 | 0.0 / 0 |
| Loop of 2025-08-06 | opposite | Scan Context | 25 | 25 | 84.0 / 0 | 40.0 / 0 | 40.0 / 0 | 36.0 / 0 |
| Loop of 2025-08-06 | same | BEVPlace++ | 6,313 | 6,240 | 88.8 / 0 | 84.8 / 0 | 85.6 / 0 | 81.6 / 0 |
| Loop of 2025-08-06 | same | EgoNN | 6,313 | 6,240 | 88.8 / 0 | 87.8 / 1 | 87.7 / 0 | 0.0 / 0 |
| Loop of 2025-08-06 | same | Scan Context | 6,313 | 6,240 | 88.8 / 0 | 68.1 / 0 | 68.1 / 0 | 67.7 / 0 |
| Loop of 2024-12-04 | opposite | BEVPlace++ | 1 | 1 | 100.0 / 0 | 100.0 / 0 | 100.0 / 0 | 100.0 / 0 |
| Loop of 2024-12-04 | opposite | EgoNN | 1 | 1 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 |
| Loop of 2024-12-04 | opposite | Scan Context | 1 | 1 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 |
| Loop of 2024-12-04 | same | BEVPlace++ | 7,626 | 7,626 | 67.4 / 0 | 45.2 / 39 | 41.3 / 0 | 38.6 / 0 |
| Loop of 2024-12-04 | same | EgoNN | 7,626 | 7,626 | 67.4 / 0 | 86.6 / 784 | 6.8 / 0 | 0.0 / 0 |
| Loop of 2024-12-04 | same | Scan Context | 7,626 | 7,626 | 67.4 / 0 | 25.8 / 413 | 12.7 / 0 | 22.0 / 160 |
| Loop of 2025-07-18 | same | BEVPlace++ | 11,189 | 11,188 | 83.5 / 0 | 84.5 / 0 | 84.5 / 0 | 84.4 / 0 |
| Loop of 2025-07-18 | same | EgoNN | 11,189 | 11,188 | 83.5 / 0 | 84.4 / 2 | 84.3 / 0 | 0.0 / 0 |
| Loop of 2025-07-18 | same | Scan Context | 11,189 | 11,188 | 83.5 / 0 | 76.6 / 30 | 69.0 / 0 | 76.3 / 28 |
| Freeway | opposite | BEVPlace++ | 9,430 | 370 | 98.6 / 0 | 28.1 / 36 | 0.8 / 0 | 11.6 / 8 |
| Freeway | opposite | EgoNN | 9,430 | 370 | 98.6 / 0 | 6.2 / 80 | 1.6 / 0 | 0.0 / 0 |
| Freeway | opposite | Scan Context | 9,430 | 370 | 98.6 / 0 | 1.1 / 51 | 0.0 / 0 | 0.5 / 36 |
| Freeway | same | BEVPlace++ | 47 | 1 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 |
| Freeway | same | EgoNN | 47 | 1 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 |
| Freeway | same | Scan Context | 47 | 1 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 |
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

A baseline is ahead:

- **Short road, same direction** (1,343 queries): BEVPlace++ 64.5% / 0 (B, oracle) and 64.0% / 0 (C) against ours
  59.6% / 0; row A 66.4% / 118. EgoNN A 77.5% / 193 and Scan Context A 66.6% / 324 find more only with many wrong
  answers (the concrete-barrier block where ours gives no answer, as in the single-scan rows).
- **Loop of 2025-07-18, same**: BEVPlace++ 84.5% / 0 (A and B) and EgoNN 84.3% / 0 (B) against ours 83.5% / 0
  (EgoNN A 84.4% / 2). Ours has 2,268 near answers on the two summer loops (762 + 1,506) (truth-height effect between drives,
  boreas_rt.md); the baselines take the height from the map keyframe.
- **Glen Shields more than 200 m from the map route, same direction** (5,938 queries): BEVPlace++ 0 wrong in every
  row, EgoNN 1 (A), 0 (B, C), against ours 5 wrong.
- **Farm control** (stored reading, ours single-scan rows): BEVPlace++ and Scan Context 0 wrong, ours 0; EgoNN A 63
  wrong.
- **Overall recall, same direction**: EgoNN A 90.5% against ours 88.2%, but with 981 wrong answers against 5.

Ours is ahead:

- **Opposite direction on every route**: freeway 98.6% / 0 against at most 28.1% / 36 (BEVPlace++ A) or 1.6% / 0
  (EgoNN B); short road 100.0% / 0 against 56.5% / 1 (BEVPlace++ A); Glen Shields 99.1-99.7% / 0 against at most
  88.9% (EgoNN A, 2 wrong).
- **Same direction without false answers**: Glen Shields other drives 99.5% / 3 against EgoNN 97.2% / 1 (A), 96.4% /
  0 (B), BEVPlace++ 88.9% / 0; loop of 2024-12-04 67.4% / 0 against EgoNN 86.6% / 784 (A) or 6.8% / 0 (B),
  BEVPlace++ 45.2% / 39 (A) or 41.3% / 0 (B); loop of 2025-08-06 88.8% / 0 against at most 87.8% / 1 (EgoNN A).
- **Far from the map drive**: at 15-30 m and 30-50 m (opposite direction) ours finds 1,581 and 1,743; the baselines
  find 0-61 and 0-9 there, row A with 551 (EgoNN) and 570 (Scan Context) wrong at 15-30 m.
- **One threshold for all routes**: ours 5 wrong in 73,664 queries; row A of each baseline has 194 (BEVPlace++),
  1,616 (EgoNN) and 1,489 (Scan Context) wrong; row B has 0 by construction but needs the truth of each route.

## 8. Joined against single scans, per baseline

Same queries for both (the single-scan rows of boreas_rt_baselines.md joined on drive and stamp). Row A: each side
with its own development value (single 55 / 20 / 0.7162; joined 57 / 14 / 0.7754). Row B: oracle per route on these
queries, for each side. found / wrong.

<!-- T:single_all -->
| Direction | Method | Queries | Single A | Joined A | Single B | Joined B |
|---|---|---|---|---|---|---|
| opposite | BEVPlace++ | 18,798 | 2,775 / 176 | 2,509 / 37 | 2,250 / 0 | 2,208 / 0 |
| opposite | EgoNN | 18,798 | 3,286 / 618 | 2,632 / 635 | 2,469 / 0 | 2,309 / 0 |
| opposite | Scan Context | 18,798 | 1,656 / 722 | 1,237 / 663 | 1,624 / 0 | 1,032 / 0 |
| same | BEVPlace++ | 54,866 | 36,560 / 1,318 | 38,500 / 157 | 34,695 / 0 | 38,233 / 0 |
| same | EgoNN | 54,866 | 43,690 / 1,351 | 43,591 / 981 | 36,013 / 0 | 36,301 / 0 |
| same | Scan Context | 54,866 | 32,506 / 1,836 | 31,023 / 826 | 24,599 / 0 | 27,960 / 0 |
<!-- /T -->

Per route (found / wrong, recall):

<!-- T:single_route -->
| Route | Direction | Method | Queries | Positives | Single A | Joined A | Single B | Joined B |
|---|---|---|---|---|---|---|---|---|
| Farm control (freeway map) | opposite | BEVPlace++ | 1,267 | 3 | 3 / 0 (66.7%) | 6 / 0 (33.3%) | 1 / 0 (33.3%) | 0 / 0 (0.0%) |
| Farm control (freeway map) | opposite | EgoNN | 1,267 | 3 | 6 / 13 (100.0%) | 4 / 32 (66.7%) | 2 / 0 (66.7%) | 2 / 2 (66.7%) |
| Farm control (freeway map) | opposite | Scan Context | 1,267 | 3 | 2 / 0 (66.7%) | 2 / 0 (66.7%) | 2 / 0 (66.7%) | 0 / 0 (0.0%) |
| Farm control (freeway map) | same | BEVPlace++ | 627 | 14 | 15 / 0 (71.4%) | 16 / 0 (71.4%) | 6 / 0 (42.9%) | 1 / 0 (7.1%) |
| Farm control (freeway map) | same | EgoNN | 627 | 14 | 23 / 8 (100.0%) | 18 / 31 (100.0%) | 9 / 0 (57.1%) | 17 / 2 (92.9%) |
| Farm control (freeway map) | same | Scan Context | 627 | 14 | 7 / 0 (50.0%) | 7 / 0 (50.0%) | 6 / 0 (42.9%) | 6 / 0 (42.9%) |
| Freeway | opposite | BEVPlace++ | 9,430 | 370 | 408 / 148 (67.6%) | 169 / 36 (28.1%) | 202 / 0 (44.3%) | 4 / 0 (0.8%) |
| Freeway | opposite | EgoNN | 9,430 | 370 | 301 / 64 (37.8%) | 111 / 80 (6.2%) | 58 / 0 (12.2%) | 16 / 0 (1.6%) |
| Freeway | opposite | Scan Context | 9,430 | 370 | 12 / 104 (3.2%) | 4 / 51 (1.1%) | 7 / 0 (1.9%) | 0 / 0 (0.0%) |
| Freeway | same | BEVPlace++ | 47 | 1 | 2 / 0 (100.0%) | 0 / 0 (0.0%) | 1 / 0 (100.0%) | 0 / 0 (0.0%) |
| Freeway | same | EgoNN | 47 | 1 | 3 / 0 (100.0%) | 0 / 0 (0.0%) | 1 / 0 (100.0%) | 0 / 0 (0.0%) |
| Freeway | same | Scan Context | 47 | 1 | 1 / 0 (100.0%) | 0 / 0 (0.0%) | 1 / 0 (100.0%) | 0 / 0 (0.0%) |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ | 602 | 234 | 185 / 0 (79.1%) | 200 / 0 (85.5%) | 161 / 0 (68.8%) | 200 / 0 (85.5%) |
| Glen Shields, dev (4 drives) | opposite | EgoNN | 602 | 234 | 226 / 0 (96.6%) | 208 / 0 (88.9%) | 199 / 0 (85.0%) | 194 / 0 (82.9%) |
| Glen Shields, dev (4 drives) | opposite | Scan Context | 602 | 234 | 129 / 0 (55.1%) | 116 / 0 (49.6%) | 126 / 0 (53.8%) | 93 / 0 (39.7%) |
| Glen Shields, dev (4 drives) | same | BEVPlace++ | 5,312 | 4,375 | 3,492 / 0 (79.3%) | 3,937 / 0 (89.5%) | 3,291 / 0 (74.8%) | 3,937 / 0 (89.5%) |
| Glen Shields, dev (4 drives) | same | EgoNN | 5,312 | 4,375 | 4,142 / 0 (94.4%) | 4,105 / 0 (93.4%) | 3,975 / 0 (90.6%) | 4,079 / 0 (92.8%) |
| Glen Shields, dev (4 drives) | same | Scan Context | 5,312 | 4,375 | 2,467 / 0 (56.4%) | 2,548 / 0 (58.2%) | 2,457 / 0 (56.2%) | 2,467 / 0 (56.4%) |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ | 7,195 | 2,418 | 1,773 / 3 (73.0%) | 1,890 / 0 (78.0%) | 1,546 / 0 (63.9%) | 1,890 / 0 (78.0%) |
| Glen Shields, other (29 drives) | opposite | EgoNN | 7,195 | 2,418 | 2,396 / 1 (97.8%) | 2,176 / 2 (88.9%) | 2,191 / 0 (90.1%) | 2,080 / 0 (85.1%) |
| Glen Shields, other (29 drives) | opposite | Scan Context | 7,195 | 2,418 | 1,498 / 7 (62.0%) | 1,107 / 32 (45.8%) | 1,478 / 0 (61.1%) | 929 / 0 (38.4%) |
| Glen Shields, other (29 drives) | same | BEVPlace++ | 23,036 | 17,284 | 14,258 / 0 (82.1%) | 15,473 / 0 (88.9%) | 13,455 / 0 (77.5%) | 15,473 / 0 (88.9%) |
| Glen Shields, other (29 drives) | same | EgoNN | 23,036 | 17,284 | 17,119 / 2 (98.7%) | 16,910 / 1 (97.3%) | 16,820 / 0 (97.0%) | 16,783 / 0 (96.7%) |
| Glen Shields, other (29 drives) | same | Scan Context | 23,036 | 17,284 | 13,273 / 19 (76.8%) | 12,794 / 59 (74.0%) | 13,242 / 0 (76.6%) | 12,555 / 0 (72.6%) |
| Loop of 2024-12-04 | opposite | BEVPlace++ | 1 | 1 | 1 / 0 (100.0%) | 1 / 0 (100.0%) | 0 / 0 (0.0%) | 1 / 0 (100.0%) |
| Loop of 2024-12-04 | opposite | EgoNN | 1 | 1 | 1 / 0 (100.0%) | 1 / 0 (100.0%) | 0 / 0 (0.0%) | 0 / 0 (0.0%) |
| Loop of 2024-12-04 | opposite | Scan Context | 1 | 1 | 0 / 0 (0.0%) | 0 / 0 (0.0%) | 0 / 0 (0.0%) | 0 / 0 (0.0%) |
| Loop of 2024-12-04 | same | BEVPlace++ | 7,626 | 7,626 | 3,324 / 1,001 (43.6%) | 3,445 / 39 (45.2%) | 2,383 / 0 (31.2%) | 3,153 / 0 (41.3%) |
| Loop of 2024-12-04 | same | EgoNN | 7,626 | 7,626 | 6,380 / 1,133 (83.7%) | 6,606 / 784 (86.6%) | 187 / 0 (2.5%) | 521 / 0 (6.8%) |
| Loop of 2024-12-04 | same | Scan Context | 7,626 | 7,626 | 3,205 / 1,356 (42.0%) | 1,969 / 413 (25.8%) | 742 / 0 (9.7%) | 968 / 0 (12.7%) |
| Loop of 2025-07-18 | same | BEVPlace++ | 11,189 | 11,188 | 9,448 / 0 (84.4%) | 9,455 / 0 (84.5%) | 9,449 / 0 (84.5%) | 9,455 / 0 (84.5%) |
| Loop of 2025-07-18 | same | EgoNN | 11,189 | 11,188 | 9,458 / 0 (84.5%) | 9,443 / 2 (84.4%) | 9,459 / 0 (84.5%) | 9,434 / 0 (84.3%) |
| Loop of 2025-07-18 | same | Scan Context | 11,189 | 11,188 | 8,453 / 115 (75.6%) | 8,569 / 30 (76.6%) | 3,997 / 0 (35.7%) | 7,718 / 0 (69.0%) |
| Loop of 2025-08-06 | opposite | BEVPlace++ | 25 | 25 | 21 / 0 (84.0%) | 20 / 0 (80.0%) | 21 / 0 (84.0%) | 20 / 0 (80.0%) |
| Loop of 2025-08-06 | opposite | EgoNN | 25 | 25 | 21 / 0 (84.0%) | 19 / 0 (76.0%) | 21 / 0 (84.0%) | 19 / 0 (76.0%) |
| Loop of 2025-08-06 | opposite | Scan Context | 25 | 25 | 13 / 0 (52.0%) | 10 / 0 (40.0%) | 13 / 0 (52.0%) | 10 / 0 (40.0%) |
| Loop of 2025-08-06 | same | BEVPlace++ | 6,313 | 6,240 | 5,177 / 0 (82.9%) | 5,298 / 0 (84.8%) | 5,314 / 0 (85.1%) | 5,349 / 0 (85.6%) |
| Loop of 2025-08-06 | same | EgoNN | 6,313 | 6,240 | 5,559 / 0 (89.0%) | 5,486 / 1 (87.8%) | 5,559 / 0 (89.0%) | 5,481 / 0 (87.7%) |
| Loop of 2025-08-06 | same | Scan Context | 6,313 | 6,240 | 4,198 / 4 (67.3%) | 4,249 / 0 (68.1%) | 4,160 / 0 (66.7%) | 4,251 / 0 (68.1%) |
| Short road | opposite | BEVPlace++ | 1,545 | 253 | 387 / 25 (91.7%) | 229 / 1 (56.5%) | 320 / 0 (83.0%) | 93 / 0 (26.1%) |
| Short road | opposite | EgoNN | 1,545 | 253 | 341 / 553 (62.1%) | 117 / 553 (25.7%) | 0 / 0 (0.0%) | 0 / 0 (0.0%) |
| Short road | opposite | Scan Context | 1,545 | 253 | 4 / 611 (1.6%) | 0 / 580 (0.0%) | 0 / 0 (0.0%) | 0 / 0 (0.0%) |
| Short road | same | BEVPlace++ | 1,343 | 1,343 | 859 / 317 (64.0%) | 892 / 118 (66.4%) | 802 / 0 (59.7%) | 866 / 0 (64.5%) |
| Short road | same | EgoNN | 1,343 | 1,343 | 1,029 / 216 (76.6%) | 1,041 / 193 (77.5%) | 12 / 0 (0.9%) | 3 / 0 (0.2%) |
| Short road | same | Scan Context | 1,343 | 1,343 | 909 / 342 (67.7%) | 894 / 324 (66.6%) | 0 / 0 (0.0%) | 1 / 0 (0.1%) |
<!-- /T -->

Does joining help a baseline on the Road Trip?

- **BEVPlace++: yes in the same direction**: more found (row A 36,560 to 38,500; oracle 34,695 to 38,233) and far
  fewer wrong answers at row A (1,318 to 157). Opposite direction: slightly fewer found (2,775 to 2,509 at A), fewer
  wrong (176 to 37).
- **EgoNN: hardly**: same direction found equal (43,690 to 43,591 at A; oracle 36,013 to 36,301), wrong 1,351 to 981;
  opposite direction fewer found (3,286 to 2,632). Its development threshold falls from 20 to 14 inliers.
- **Scan Context: mixed**: fewer found at A (32,506 to 31,023) with half the wrong answers (1,836 to 826); oracle
  found up in the same direction (24,599 to 27,960), down in the opposite direction (1,624 to 1,032).
- On the six car sets joining hurt EgoNN strongly and BEVPlace++ on KITTI (baselines_same_and_mapthreshold.md); on the
  Road Trip the effect on EgoNN is small and BEVPlace++ gains.

## 9. Limits

- Routes not run: farm loop, freeway drive 2025-08-13-11-52 (the only same-direction freeway drive), two farm-control
  drives (lab NAS too slow); two drives of loop 2025-08-06 pending (no A odometry). Section 2.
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
  (workers), `doc_tables.py` (fills the tables of this document).
- Cache: `/media/leonard/T9/ellipse-recog/rt_baselines_same/` (`maps/<method>/<route>/`, `runs/` BEVPlace++ and Scan
  Context, `runs_egonn/`). Tables: `data/work/demos/boreas_rt_baselines_same/` (`thresholds_A.json`, `eval/`,
  `eval_ufa_a/`, `eval_ufa3/`, logs).
- Deviations from the brief: map and query jobs split into parts (map parts of 2,500 keyframes, query chunks of 1,500;
  200 for NAS drives) to keep GPU-lock holds short; three BEVPlace++ map parts were killed at the 4 GB job limit and
  built again at 8 GB.
