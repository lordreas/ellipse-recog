# Boreas Road Trip: four baselines with the protocol of our run (2026-12-23/24)

BEVPlace++, EgoNN, Scan Context and BTC ran on every Road Trip query of our run (docs/boreas_rt.md; all 73 drives in
`data/work/demos/boreas_rt_full/summary.md`): the same map drives, map keyframes, query scans, truth and labels.
Ours is not run again: its numbers are the stored rows of the single-scan row (frozen final design, `ours_uf_car`).

## 1. Protocol

| Item | Value |
|---|---|
| Routes | 7 routes, one map drive each (as our run): short road, Glen Shields (2020 map), loops of 2025-08-06, 2024-12-04 and 2025-07-18, farm loop, freeway (map 2025-07-18-16-24, full drive). Control: the 3 farm drives of the first chain against the freeway map |
| Map entries | the 2 m keyframes of the map drive with their truth poses (map builder of our run; the keyframe counts equal ours on every route: 800, 3,196, 3,523, 4,042, 4,178, 5,927, 20,011) |
| Queries | the 109,343 query scans of our stored rows (one every 5 m), read by stamp; de-skewed to the paired image time, points within 1 m removed (`rt.py Drive`, the same function as our run); single scans for every method |
| Labels | found = within 2 m and 5 deg of the truth; near = within 15 m; wrong = beyond 15 m (a false answer); none = no answer (score not above the threshold) |
| Recall | found among the queries with a map keyframe within 5 m |
| Place recall | first retrieved map keyframe within 5 m (horizontal) of the truth, answer accepted; for ours: the answer within 5 m. A baseline is not punished here for its pose step |
| Direction | same / opposite: query heading against the nearest map keyframe (from our rows) |
| Glen Shields | split in the 4 development drives of row A and the other 29 drives |
| Ground truth | read only by the evaluator (`rtb_eval.py`); the query step gets the scan only |

Methods (the wrappers of the KITTI, MulRan and Sejong runs, `scripts/spires_baselines/run.py` and `egonn_adapter.py`,
unchanged; released weights, no retraining):

| Method | Retrieval | Pose | Score |
|---|---|---|---|
| BEVPlace++ | official network, released KITTI weights, crop 40 m, 0.4 m cells, global descriptor, first candidate | FAST key points and local features of the first candidate, 2-point RANSAC: x, y, yaw; height, roll and pitch from the map keyframe (its own pose step, as before) | RANSAC inliers |
| EgoNN | official code (graphics-processor build), released weights (MulRan Sejong and Apollo-SouthBay), global descriptor, first candidate | 128 key points, RANSAC of the upstream evaluation: 6 DoF | RANSAC inliers |
| Scan Context | 20 x 60, 80 m, ring-key kd-tree, 10 candidates, column-shift search | pose of the best map keyframe, turned by the best column shift (no metric step; as before) | 1 - cosine distance |
| BTC | released core, upstream outdoor configuration, every keyframe a candidate, plane ICP off | its own verification: 6 DoF against the best keyframe | plane verification score |

- EgoNN ground cut (the one value set for this sensor): -1.9 m in the sensor frame. The Boreas ground lies at -2.13 m
  (median of the lowest-height mode of 40 map scans at 4-12 m range); +0.23 m is the rule of EgoNN's KITTI loader
  (-1.5 m at 1.73 m sensor height), the setting of our KITTI run.
- BTC: single-scan map entries and queries (as in our KITTI stage 1). The MulRan runs used key frames of 10 scans; the
  query drives here are thinned to one scan every 5 m.
- BEVPlace++ on the freeway map (20,011 keyframes): the adapter keeps the whole map in lists and was killed at 12 GB.
  The map is built and searched in 4 parts; the answer is the part with the highest first global similarity, with
  RANSAC on that candidate: the same answer as one map (checked on the short road with 3 parts: first candidate equal
  in 60 of 60 queries, inlier count in 58 of 60).
- **BTC on the freeway route and the farm control: not run.** Its server was killed at the 8 GB limit per job with
  the 20,011 freeway keyframes (as STD on Sejong). BTC totals below leave these two sets out.

## 2. Thresholds

A baseline answers if its score is above the threshold. Ours uses its frozen values on all routes (thresholds from
the map, no tuning).

| Row | Where the value comes from | BEVPlace++ | EgoNN | Scan Context | BTC |
|---|---|---|---|---|---|
| A, development | the 4 Glen Shields drives of the first chain (2024-12-03-10-24, 2025-02-15-16-58, 2025-09-22-13-16, 2024-12-10-12-07; 4,609 positives, 1,167 queries more than 200 m from the map route): the highest score of a wrong answer there = the lowest threshold with no false answer on these drives | 55 | 20 | 0.7162 | 0.2982 |
| B, oracle | per route: the highest score of a wrong answer of the route, chosen with its truth (recall at 100% precision); the farm control uses the freeway value | 31-221 by route | 16-112 | 0.73-1.0 | 0.035-0.83 |
| C, frozen elsewhere | MulRan across sessions, the nearest earlier data set (city drives of a car LiDAR on another day; docs/lidar_benchmarks.md B.2; also used on Sejong) | 58 | 99 | 0.8398 | 0.7778 |

Row B per route (short, Glen, loop 08-06, loop 12-04, farm, loop 07-18, freeway): BEVPlace++ 98, 65, 31, 123, 221, 32,
131; EgoNN 112, 26, 16, 88, 52, 16, 49; Scan Context 0.9994, 0.7312, 0.7417, 0.8721, 1.0 (no answer), 0.8978, 0.812;
BTC 0.035, 0.472, 0.602, 0.045, 0.831, 0.695, -. All values: `data/work/demos/boreas_rt_baselines/eval.json`.

Row C is a poor fit for EgoNN: its inlier counts on Boreas are lower than on MulRan (right answers mostly 50-100), so
99 leaves almost no answer. The KITTI development values (BEVPlace++ 66, EgoNN 75, Scan Context 0.8859, BTC 0.1271)
give, over all routes except the control (recall / wrong, same; opposite): BEVPlace++ 73.3% / 1,150; 65.9% / 42.
EgoNN 21.0% / 296; 0.5% / 0. Scan Context 22.9% / 594; 7.8% / 0. BTC 28.3% / 39; 9.8% / 0.

## 3. Main result

Recall among the queries within 5 m of the map drive / wrong answers (beyond 15 m), per route and direction:

| Route | Direction | Positives | Ours (frozen) | BEVPlace++ A | BEVPlace++ B | BEVPlace++ C | EgoNN A | EgoNN B | EgoNN C | Scan Context A | Scan Context B | Scan Context C | BTC A | BTC B | BTC C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Short road | opposite | 253 | 100.0 / 1 | 91.7 / 25 | 83.0 / 0 | 91.7 / 13 | 62.1 / 553 | 0.0 / 0 | 0.0 / 0 | 1.6 / 611 | 0.0 / 0 | 0.0 / 10 | 22.1 / 0 | 33.6 / 0 | 1.6 / 0 |
| Short road | same | 1,343 | 57.7 / 0 | 64.0 / 317 | 59.7 / 0 | 63.7 / 291 | 76.6 / 216 | 0.9 / 0 | 8.7 / 112 | 67.7 / 342 | 0.0 / 0 | 57.5 / 342 | 26.9 / 0 | 27.6 / 0 | 18.6 / 0 |
| Glen Shields, dev (4 drives) | opposite | 234 | 90.6 / 0 | 79.1 / 0 | 68.8 / 0 | 75.2 / 0 | 96.6 / 0 | 85.0 / 0 | 0.0 / 0 | 55.1 / 0 | 53.8 / 0 | 21.4 / 0 | 6.8 / 0 | 6.4 / 0 | 1.3 / 0 |
| Glen Shields, dev (4 drives) | same | 4,375 | 94.8 / 3 | 79.3 / 0 | 74.8 / 0 | 78.0 / 0 | 94.4 / 0 | 90.6 / 0 | 0.0 / 0 | 56.4 / 0 | 56.2 / 0 | 30.2 / 0 | 30.5 / 0 | 24.9 / 0 | 6.1 / 0 |
| Glen Shields, other (29 drives) | opposite | 2,418 | 83.5 / 1 | 73.0 / 3 | 63.9 / 0 | 70.0 / 3 | 97.8 / 1 | 90.1 / 0 | 0.0 / 0 | 62.0 / 7 | 61.1 / 0 | 30.7 / 0 | 6.1 / 0 | 5.3 / 0 | 1.4 / 0 |
| Glen Shields, other (29 drives) | same | 17,284 | 92.9 / 5 | 82.1 / 0 | 77.5 / 0 | 80.7 / 0 | 98.7 / 2 | 97.0 / 0 | 0.0 / 0 | 76.8 / 19 | 76.6 / 0 | 50.1 / 0 | 28.5 / 3 | 23.3 / 0 | 5.5 / 0 |
| Loop of 2025-08-06 | opposite | 48 | 91.7 / 0 | 91.7 / 0 | 91.7 / 0 | 91.7 / 0 | 89.6 / 0 | 89.6 / 0 | 0.0 / 0 | 70.8 / 0 | 70.8 / 0 | 66.7 / 0 | 60.4 / 0 | 41.7 / 0 | 2.1 / 0 |
| Loop of 2025-08-06 | same | 9,426 | 88.0 / 0 | 81.7 / 0 | 83.8 / 0 | 81.3 / 0 | 87.9 / 0 | 87.9 / 0 | 0.6 / 0 | 66.9 / 4 | 66.3 / 0 | 55.8 / 0 | 57.7 / 11 | 47.0 / 0 | 11.1 / 0 |
| Loop of 2024-12-04 | opposite | 1 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 |
| Loop of 2024-12-04 | same | 7,626 | 63.6 / 0 | 43.6 / 1001 | 31.2 / 0 | 43.3 / 843 | 83.7 / 1133 | 2.5 / 0 | 0.3 / 0 | 42.0 / 1356 | 9.7 / 0 | 14.2 / 34 | 17.7 / 0 | 18.1 / 0 | 10.0 / 0 |
| Farm loop | opposite | 24 | 100.0 / 0 | 100.0 / 0 | 25.0 / 0 | 100.0 / 0 | 100.0 / 0 | 91.7 / 0 | 0.0 / 0 | 91.7 / 0 | 0.0 / 0 | 50.0 / 0 | 37.5 / 0 | 16.7 / 0 | 16.7 / 0 |
| Farm loop | same | 17,254 | 79.3 / 0 | 78.4 / 557 | 48.2 / 0 | 78.2 / 508 | 80.9 / 142 | 57.7 / 0 | 1.7 / 0 | 60.9 / 1560 | 0.0 / 0 | 47.2 / 553 | 16.7 / 4 | 9.6 / 0 | 12.4 / 2 |
| Loop of 2025-07-18 | same | 11,188 | 81.4 / 0 | 84.4 / 0 | 84.5 / 0 | 84.4 / 0 | 84.5 / 0 | 84.5 / 0 | 3.1 / 0 | 75.6 / 115 | 35.7 / 0 | 70.0 / 2 | 21.5 / 5 | 17.0 / 0 | 11.9 / 0 |
| Freeway | opposite | 370 | 88.9 / 0 | 67.6 / 148 | 30.3 / 0 | 66.8 / 106 | 37.8 / 64 | 12.2 / 0 | 0.0 / 0 | 3.2 / 104 | 1.9 / 0 | 1.4 / 0 | not run | not run | not run |
| Freeway | same | 9,334 | 94.9 / 0 | 66.8 / 99 | 44.1 / 0 | 66.2 / 75 | 99.0 / 0 | 77.7 / 0 | 0.3 / 0 | 48.1 / 9 | 19.7 / 0 | 12.4 / 0 | not run | not run | not run |
| Farm control (freeway map) | opposite | 9 | 100.0 / 0 | 66.7 / 0 | 11.1 / 0 | 66.7 / 0 | 88.9 / 40 | 55.6 / 0 | 0.0 / 0 | 44.4 / 3 | 44.4 / 0 | 33.3 / 0 | not run | not run | not run |
| Farm control (freeway map) | same | 53 | 100.0 / 0 | 92.5 / 0 | 64.2 / 0 | 92.5 / 0 | 96.2 / 54 | 50.9 / 0 | 0.0 / 0 | 75.5 / 4 | 67.9 / 0 | 58.5 / 0 | not run | not run | not run |

Per direction over all routes except the control (BTC without the freeway): found / wrong, recall.

| Row | Same direction (77,830 positives; BTC 68,496) | Opposite direction (3,348 positives; BTC 2,978) |
|---|---|---|
| Ours (frozen) | 66,183 / 8, 84.5% | 4,877 / 2, 86.1% |
| BEVPlace++ A | 58,891 / 1,974, 75.5% | 2,822 / 176, 74.7% |
| BEVPlace++ B (oracle) | 49,715 / 0, 63.7% | 2,195 / 0, 62.0% |
| BEVPlace++ C | 58,442 / 1,717, 74.9% | 2,724 / 122, 72.2% |
| EgoNN A | 69,685 / 1,493, 89.3% | 3,332 / 618, 88.3% |
| EgoNN B (oracle) | 55,979 / 0, 71.8% | 2,513 / 0, 74.3% |
| EgoNN C | 864 / 112, 1.1% | 0 / 0, 0.0% |
| Scan Context A | 49,605 / 3,405, 63.7% | 1,699 / 722, 50.7% |
| Scan Context B (oracle) | 28,533 / 0, 36.7% | 1,645 / 0, 49.1% |
| Scan Context C | 34,214 / 931, 44.0% | 841 / 10, 25.1% |
| BTC A | 18,750 / 23, 27.3% | 385 / 0, 8.7% |
| BTC B (oracle) | 14,892 / 0, 21.7% | 385 / 0, 8.5% |
| BTC C | 6,756 / 2, 9.9% | 50 / 0, 1.5% |

False answers where the place is not in the map (wrong answers; queries):

| Set | Ours | BEVPlace++ A / B / C | EgoNN A / B / C | Scan Context A / B / C | BTC A / B / C |
|---|---|---|---|---|---|
| Glen Shields, more than 200 m from the map route, same (5,938) | 8 | 0 / 0 / 0 | 1 / 0 / 0 | 12 / 0 / 0 | 0 / 0 / 0 |
| Glen Shields, more than 200 m from the map route, opposite (4,128) | 1 | 3 / 0 / 3 | 1 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 |
| Farm control against the freeway map, same (1,925) | 0 | 0 / 0 / 0 | 54 / 0 / 0 | 4 / 0 / 0 | not run |
| Farm control against the freeway map, opposite (3,830) | 0 | 0 / 0 / 0 | 40 / 0 / 0 | 3 / 0 / 0 | not run |

## 4. Where a baseline leads and where ours leads

A baseline finds more than ours (recall), with no more wrong answers than ours:

- **EgoNN, Glen Shields** (city, map 4-5 years older): other 29 drives, same 98.7% / 2 wrong (A) and 97.0% / 0 (B)
  against ours 92.9% / 5; opposite 97.8% / 1 (A), 90.1% / 0 (B) against 83.5% / 1. Development drives, opposite
  96.6% / 0 (A) against 90.6% / 0 (in-sample for A). Same direction on the development drives: 94.4% (A) against
  94.8%.
- **EgoNN, freeway same direction**: 99.0% / 0 (A) against ours 94.9% / 0. The same threshold gives 64 wrong in the
  opposite direction and 94 on the farm control (ours 0); its oracle B for the route is 77.7% / 0.
- **EgoNN and BEVPlace++, loop of 2025-07-18**: 84.5% / 0 and 84.4% / 0 in rows A and B against ours 81.4% / 0. Place
  recall BEVPlace++ 99.5% against ours 93.9%. Part of the gap is the truth-height effect of this loop (docs/boreas_rt.md;
  ours within 2 m horizontally: 94.0%).
- **BEVPlace++, short road, same direction**: 59.7% / 0 (B, oracle) against 57.7% / 0.
- Equal: loop of 2025-08-06, opposite (BEVPlace++ 91.7%, ours 91.7%); EgoNN same 87.9% / 0 against 88.0% / 0.

A baseline finds more than ours only with many wrong answers (row A or C):

- Short road, same: EgoNN 76.6% / 216, Scan Context 67.7% / 342, BEVPlace++ 64.0% / 317 against 57.7% / 0 (the
  concrete-barrier block where ours gives no answer).
- Loop of 2024-12-04, same: EgoNN 83.7% / 1,133 against 63.6% / 0. Farm loop, same: EgoNN 80.9% / 142 against
  79.3% / 0.

A baseline has fewer false answers than ours:

- Glen Shields more than 200 m from the map route: BEVPlace++ 0 (same direction, every row), BTC 0, the B rows 0,
  against ours 8 (same) and 1 (opposite). Glen Shields development drives, same: ours 3 wrong, every baseline 0 (these
  3 are among the 8 far ones). Short road, opposite: BEVPlace++ B and BTC 0 against ours 1.

Ours leads:

- **Freeway**: opposite 88.9% / 0 against at most 67.6% / 148 (BEVPlace++ A) or 30.3% / 0 (B); same 94.9% against
  BEVPlace++ 66.8% / 99 and Scan Context 48.1% / 9 (EgoNN above).
- **Without false answers at a usable threshold**: farm loop same 79.3% / 0 (best baseline with 0 wrong: EgoNN B
  57.7%); loop of 2024-12-04 same 63.6% / 0 (best with 0 wrong: BEVPlace++ B 31.2%); short road opposite 100% / 1
  (BEVPlace++ B 83.0% / 0).
- **Fall-off with the distance to the map drive**: ours keeps found answers 15-50 m from the map drive (Glen Shields
  other drives: same 93.2% at 15-30 m and 83.6% at 30-50 m; opposite 95.4% and 71.6%; freeway opposite 32.7% at
  15-30 m); every baseline is at 0-4% there (BTC 15-37% at 15-30 m on Glen Shields).
- **One setting for every route and the control**: ours 10 wrong answers in 109,343 queries with frozen values. No
  baseline threshold has both: row A gives every learned baseline hundreds of wrong answers on other routes; row B
  (truth of each route) costs 10-40 points of recall on most routes.

## 5. Limits of the comparison

- One map drive per route; single scans for every method (no accumulation row for the baselines, no BTC key frames).
- Row A is tuned on 4 of 33 Glen Shields drives; that line is in-sample for row A. Row B uses the truth of each route:
  an upper bound, not a usable setting.
- EgoNN's ground cut (-1.9 m) is the one value set for this sensor (rule of its KITTI loader); no other value was
  tried.
- Scan Context has no metric pose step: its position is the map keyframe position (keyframes every 2 m), so its found
  count is below its place count by design; the place recall column (section 7) shows the retrieval alone.
- BTC not run on the freeway and the farm control (memory, section 1).
- The near answers of the 2025 summer loops come from truth-height errors between drives (docs/boreas_rt.md); they
  affect every method (all take the height from the map keyframe or fit it to the map).
- Run time per query is not reported: other agents shared the GPU and the processor during the whole run. (Median
  wall time per query in the rows, without the scan read, shared machine, not a timing result: BEVPlace++ 39 ms,
  EgoNN 40 ms, Scan Context 9 ms, BTC 253 ms.)

## 6. Code and files

- `scripts/boreas/rt_baselines/rtb.py` (plan: query lists from the stored rows; map; query), `rtb_eval.py`
  (evaluator: labels, thresholds, tables), `chain.sh` (BEVPlace++ and Scan Context), `chain2.sh` (EgoNN, BTC).
- Cache (maps, rows): `/media/leonard/T9/ellipse-recog/rt_baselines/` (`maps/<method>/<route>/`, `runs/` for
  BEVPlace++ and Scan Context, `runs_egonn/`, `runs_btc/`; 43 GB, mostly the BTC map clouds). Tables and numbers:
  `data/work/demos/boreas_rt_baselines/` (`eval.json`, `tables.md`, `chain.log`).

## 7. Full tables (generated by `rtb_eval.py`)

Rows: 109,343 queries with baseline rows; 0 without. Thresholds: bevplace|A 55, bevplace|C 58, bevplace|K 66, bevplace|B|short 98, bevplace|B|glen 65, bevplace|B|l0806 31, bevplace|B|l1204 123, bevplace|B|farm 221, bevplace|B|l0718 32, bevplace|B|freeway 131, egonn|A 20, egonn|C 99, egonn|K 75, egonn|B|short 112, egonn|B|glen 26, egonn|B|l0806 16, egonn|B|l1204 88, egonn|B|farm 52, egonn|B|l0718 16, egonn|B|freeway 49, sc|A 0.7162, sc|C 0.8398, sc|K 0.8859, sc|B|short 0.9994, sc|B|glen 0.7312, sc|B|l0806 0.7417, sc|B|l1204 0.8721, sc|B|farm 1, sc|B|l0718 0.8978, sc|B|freeway 0.812, btc|A 0.2982, btc|C 0.7778, btc|K 0.1271, btc|B|short 0.03502, btc|B|glen 0.4715, btc|B|l0806 0.6023, btc|B|l1204 0.04516, btc|B|farm 0.8306, btc|B|l0718 0.695, btc|B|freeway nan

### Per route and direction

| Route | Direction | Method | Queries | Found | Near | Wrong | None | Recall (map within 5 m) | Place recall |
|---|---|---|---|---|---|---|---|---|---|
| Short road | opposite | Ours (frozen) | 1,545 | 628 | 1 | 1 | 915 | 100.0% of 253 | 100.0% |
| Short road | opposite | BEVPlace++ A | 1,545 | 387 | 0 | 25 | 1,133 | 91.7% of 253 | 68.4% |
| Short road | opposite | BEVPlace++ B | 1,545 | 320 | 0 | 0 | 1,225 | 83.0% of 253 | 65.2% |
| Short road | opposite | BEVPlace++ C | 1,545 | 385 | 0 | 13 | 1,147 | 91.7% of 253 | 68.4% |
| Short road | opposite | EgoNN A | 1,545 | 341 | 16 | 553 | 635 | 62.1% of 253 | 45.5% |
| Short road | opposite | EgoNN B | 1,545 | 0 | 0 | 0 | 1,545 | 0.0% of 253 | 0.0% |
| Short road | opposite | EgoNN C | 1,545 | 0 | 0 | 0 | 1,545 | 0.0% of 253 | 0.0% |
| Short road | opposite | Scan Context A | 1,545 | 4 | 29 | 611 | 901 | 1.6% of 253 | 2.8% |
| Short road | opposite | Scan Context B | 1,545 | 0 | 0 | 0 | 1,545 | 0.0% of 253 | 0.0% |
| Short road | opposite | Scan Context C | 1,545 | 0 | 0 | 10 | 1,535 | 0.0% of 253 | 0.0% |
| Short road | opposite | BTC A | 1,545 | 124 | 1 | 0 | 1,420 | 22.1% of 253 | 6.3% |
| Short road | opposite | BTC B | 1,545 | 179 | 1 | 0 | 1,365 | 33.6% of 253 | 9.5% |
| Short road | opposite | BTC C | 1,545 | 7 | 0 | 0 | 1,538 | 1.6% of 253 | 0.8% |
| Short road | same | Ours (frozen) | 1,343 | 775 | 0 | 0 | 568 | 57.7% of 1,343 | 57.7% |
| Short road | same | BEVPlace++ A | 1,343 | 859 | 76 | 317 | 91 | 64.0% of 1,343 | 66.1% |
| Short road | same | BEVPlace++ B | 1,343 | 802 | 24 | 0 | 517 | 59.7% of 1,343 | 60.9% |
| Short road | same | BEVPlace++ C | 1,343 | 856 | 66 | 291 | 130 | 63.7% of 1,343 | 65.6% |
| Short road | same | EgoNN A | 1,343 | 1,029 | 98 | 216 | 0 | 76.6% of 1,343 | 79.9% |
| Short road | same | EgoNN B | 1,343 | 12 | 1 | 0 | 1,330 | 0.9% of 1,343 | 0.9% |
| Short road | same | EgoNN C | 1,343 | 117 | 72 | 112 | 1,042 | 8.7% of 1,343 | 11.2% |
| Short road | same | Scan Context A | 1,343 | 909 | 86 | 342 | 6 | 67.7% of 1,343 | 70.7% |
| Short road | same | Scan Context B | 1,343 | 0 | 3 | 0 | 1,340 | 0.0% of 1,343 | 0.1% |
| Short road | same | Scan Context C | 1,343 | 772 | 73 | 342 | 156 | 57.5% of 1,343 | 59.8% |
| Short road | same | BTC A | 1,343 | 361 | 0 | 0 | 982 | 26.9% of 1,343 | 19.2% |
| Short road | same | BTC B | 1,343 | 371 | 0 | 0 | 972 | 27.6% of 1,343 | 19.3% |
| Short road | same | BTC C | 1,343 | 250 | 0 | 0 | 1,093 | 18.6% of 1,343 | 15.1% |
| Glen Shields, dev (4 drives) | opposite | Ours (frozen) | 602 | 212 | 0 | 0 | 390 | 90.6% of 234 | 90.6% |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ A | 602 | 185 | 1 | 0 | 416 | 79.1% of 234 | 77.4% |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ B | 602 | 161 | 0 | 0 | 441 | 68.8% of 234 | 67.9% |
| Glen Shields, dev (4 drives) | opposite | BEVPlace++ C | 602 | 176 | 0 | 0 | 426 | 75.2% of 234 | 73.5% |
| Glen Shields, dev (4 drives) | opposite | EgoNN A | 602 | 226 | 0 | 0 | 376 | 96.6% of 234 | 96.6% |
| Glen Shields, dev (4 drives) | opposite | EgoNN B | 602 | 199 | 0 | 0 | 403 | 85.0% of 234 | 85.0% |
| Glen Shields, dev (4 drives) | opposite | EgoNN C | 602 | 0 | 0 | 0 | 602 | 0.0% of 234 | 0.0% |
| Glen Shields, dev (4 drives) | opposite | Scan Context A | 602 | 129 | 15 | 0 | 458 | 55.1% of 234 | 61.5% |
| Glen Shields, dev (4 drives) | opposite | Scan Context B | 602 | 126 | 13 | 0 | 463 | 53.8% of 234 | 59.4% |
| Glen Shields, dev (4 drives) | opposite | Scan Context C | 602 | 50 | 2 | 0 | 550 | 21.4% of 234 | 22.2% |
| Glen Shields, dev (4 drives) | opposite | BTC A | 602 | 16 | 0 | 0 | 586 | 6.8% of 234 | 3.4% |
| Glen Shields, dev (4 drives) | opposite | BTC B | 602 | 15 | 0 | 0 | 587 | 6.4% of 234 | 3.0% |
| Glen Shields, dev (4 drives) | opposite | BTC C | 602 | 3 | 0 | 0 | 599 | 1.3% of 234 | 0.9% |
| Glen Shields, dev (4 drives) | same | Ours (frozen) | 5,312 | 4,167 | 2 | 3 | 1,140 | 94.8% of 4,375 | 94.8% |
| Glen Shields, dev (4 drives) | same | BEVPlace++ A | 5,312 | 3,492 | 3 | 0 | 1,817 | 79.3% of 4,375 | 77.8% |
| Glen Shields, dev (4 drives) | same | BEVPlace++ B | 5,312 | 3,291 | 1 | 0 | 2,020 | 74.8% of 4,375 | 73.6% |
| Glen Shields, dev (4 drives) | same | BEVPlace++ C | 5,312 | 3,435 | 2 | 0 | 1,875 | 78.0% of 4,375 | 76.6% |
| Glen Shields, dev (4 drives) | same | EgoNN A | 5,312 | 4,142 | 0 | 0 | 1,170 | 94.4% of 4,375 | 93.7% |
| Glen Shields, dev (4 drives) | same | EgoNN B | 5,312 | 3,975 | 0 | 0 | 1,337 | 90.6% of 4,375 | 90.1% |
| Glen Shields, dev (4 drives) | same | EgoNN C | 5,312 | 0 | 0 | 0 | 5,312 | 0.0% of 4,375 | 0.0% |
| Glen Shields, dev (4 drives) | same | Scan Context A | 5,312 | 2,467 | 171 | 0 | 2,674 | 56.4% of 4,375 | 60.2% |
| Glen Shields, dev (4 drives) | same | Scan Context B | 5,312 | 2,457 | 130 | 0 | 2,725 | 56.2% of 4,375 | 59.1% |
| Glen Shields, dev (4 drives) | same | Scan Context C | 5,312 | 1,320 | 6 | 0 | 3,986 | 30.2% of 4,375 | 30.3% |
| Glen Shields, dev (4 drives) | same | BTC A | 5,312 | 1,334 | 1 | 0 | 3,977 | 30.5% of 4,375 | 13.7% |
| Glen Shields, dev (4 drives) | same | BTC B | 5,312 | 1,088 | 1 | 0 | 4,223 | 24.9% of 4,375 | 12.8% |
| Glen Shields, dev (4 drives) | same | BTC C | 5,312 | 265 | 0 | 0 | 5,047 | 6.1% of 4,375 | 4.2% |
| Glen Shields, other (29 drives) | opposite | Ours (frozen) | 7,195 | 2,400 | 0 | 1 | 4,794 | 83.5% of 2,418 | 83.5% |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ A | 7,195 | 1,773 | 1 | 3 | 5,418 | 73.0% of 2,418 | 70.9% |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ B | 7,195 | 1,546 | 1 | 0 | 5,648 | 63.9% of 2,418 | 62.4% |
| Glen Shields, other (29 drives) | opposite | BEVPlace++ C | 7,195 | 1,696 | 1 | 3 | 5,495 | 70.0% of 2,418 | 68.0% |
| Glen Shields, other (29 drives) | opposite | EgoNN A | 7,195 | 2,396 | 0 | 1 | 4,798 | 97.8% of 2,418 | 96.9% |
| Glen Shields, other (29 drives) | opposite | EgoNN B | 7,195 | 2,191 | 0 | 0 | 5,004 | 90.1% of 2,418 | 89.5% |
| Glen Shields, other (29 drives) | opposite | EgoNN C | 7,195 | 0 | 0 | 0 | 7,195 | 0.0% of 2,418 | 0.0% |
| Glen Shields, other (29 drives) | opposite | Scan Context A | 7,195 | 1,498 | 126 | 7 | 5,564 | 62.0% of 2,418 | 67.2% |
| Glen Shields, other (29 drives) | opposite | Scan Context B | 7,195 | 1,478 | 112 | 0 | 5,605 | 61.1% of 2,418 | 65.8% |
| Glen Shields, other (29 drives) | opposite | Scan Context C | 7,195 | 742 | 1 | 0 | 6,452 | 30.7% of 2,418 | 30.7% |
| Glen Shields, other (29 drives) | opposite | BTC A | 7,195 | 206 | 1 | 0 | 6,988 | 6.1% of 2,418 | 2.8% |
| Glen Shields, other (29 drives) | opposite | BTC B | 7,195 | 166 | 1 | 0 | 7,028 | 5.3% of 2,418 | 2.6% |
| Glen Shields, other (29 drives) | opposite | BTC C | 7,195 | 35 | 0 | 0 | 7,160 | 1.4% of 2,418 | 1.0% |
| Glen Shields, other (29 drives) | same | Ours (frozen) | 23,036 | 16,353 | 4 | 5 | 6,674 | 92.9% of 17,284 | 92.9% |
| Glen Shields, other (29 drives) | same | BEVPlace++ A | 23,036 | 14,258 | 13 | 0 | 8,765 | 82.1% of 17,284 | 79.4% |
| Glen Shields, other (29 drives) | same | BEVPlace++ B | 23,036 | 13,455 | 10 | 0 | 9,571 | 77.5% of 17,284 | 75.7% |
| Glen Shields, other (29 drives) | same | BEVPlace++ C | 23,036 | 14,011 | 13 | 0 | 9,012 | 80.7% of 17,284 | 78.3% |
| Glen Shields, other (29 drives) | same | EgoNN A | 23,036 | 17,119 | 1 | 2 | 5,914 | 98.7% of 17,284 | 98.0% |
| Glen Shields, other (29 drives) | same | EgoNN B | 23,036 | 16,820 | 0 | 0 | 6,216 | 97.0% of 17,284 | 96.5% |
| Glen Shields, other (29 drives) | same | EgoNN C | 23,036 | 0 | 0 | 0 | 23,036 | 0.0% of 17,284 | 0.0% |
| Glen Shields, other (29 drives) | same | Scan Context A | 23,036 | 13,273 | 720 | 19 | 9,024 | 76.8% of 17,284 | 80.8% |
| Glen Shields, other (29 drives) | same | Scan Context B | 23,036 | 13,242 | 631 | 0 | 9,163 | 76.6% of 17,284 | 80.2% |
| Glen Shields, other (29 drives) | same | Scan Context C | 23,036 | 8,653 | 40 | 0 | 14,343 | 50.1% of 17,284 | 50.3% |
| Glen Shields, other (29 drives) | same | BTC A | 23,036 | 4,965 | 3 | 3 | 18,065 | 28.5% of 17,284 | 13.7% |
| Glen Shields, other (29 drives) | same | BTC B | 23,036 | 4,056 | 2 | 0 | 18,978 | 23.3% of 17,284 | 12.7% |
| Glen Shields, other (29 drives) | same | BTC C | 23,036 | 947 | 0 | 0 | 22,089 | 5.5% of 17,284 | 3.9% |
| Loop of 2025-08-06 | opposite | Ours (frozen) | 48 | 44 | 4 | 0 | 0 | 91.7% of 48 | 100.0% |
| Loop of 2025-08-06 | opposite | BEVPlace++ A | 48 | 44 | 4 | 0 | 0 | 91.7% of 48 | 97.9% |
| Loop of 2025-08-06 | opposite | BEVPlace++ B | 48 | 44 | 4 | 0 | 0 | 91.7% of 48 | 97.9% |
| Loop of 2025-08-06 | opposite | BEVPlace++ C | 48 | 44 | 4 | 0 | 0 | 91.7% of 48 | 97.9% |
| Loop of 2025-08-06 | opposite | EgoNN A | 48 | 43 | 5 | 0 | 0 | 89.6% of 48 | 97.9% |
| Loop of 2025-08-06 | opposite | EgoNN B | 48 | 43 | 5 | 0 | 0 | 89.6% of 48 | 97.9% |
| Loop of 2025-08-06 | opposite | EgoNN C | 48 | 0 | 0 | 0 | 48 | 0.0% of 48 | 0.0% |
| Loop of 2025-08-06 | opposite | Scan Context A | 48 | 34 | 8 | 0 | 6 | 70.8% of 48 | 87.5% |
| Loop of 2025-08-06 | opposite | Scan Context B | 48 | 34 | 8 | 0 | 6 | 70.8% of 48 | 87.5% |
| Loop of 2025-08-06 | opposite | Scan Context C | 48 | 32 | 2 | 0 | 14 | 66.7% of 48 | 70.8% |
| Loop of 2025-08-06 | opposite | BTC A | 48 | 29 | 3 | 0 | 16 | 60.4% of 48 | 39.6% |
| Loop of 2025-08-06 | opposite | BTC B | 48 | 20 | 3 | 0 | 25 | 41.7% of 48 | 31.2% |
| Loop of 2025-08-06 | opposite | BTC C | 48 | 1 | 0 | 0 | 47 | 2.1% of 48 | 2.1% |
| Loop of 2025-08-06 | same | Ours (frozen) | 9,510 | 8,311 | 1,153 | 0 | 46 | 88.0% of 9,426 | 99.2% |
| Loop of 2025-08-06 | same | BEVPlace++ A | 9,510 | 7,717 | 1,049 | 0 | 744 | 81.7% of 9,426 | 89.9% |
| Loop of 2025-08-06 | same | BEVPlace++ B | 9,510 | 7,910 | 1,109 | 0 | 491 | 83.8% of 9,426 | 91.8% |
| Loop of 2025-08-06 | same | BEVPlace++ C | 9,510 | 7,680 | 1,041 | 0 | 789 | 81.3% of 9,426 | 89.6% |
| Loop of 2025-08-06 | same | EgoNN A | 9,510 | 8,299 | 1,150 | 0 | 61 | 87.9% of 9,426 | 98.6% |
| Loop of 2025-08-06 | same | EgoNN B | 9,510 | 8,300 | 1,150 | 0 | 60 | 87.9% of 9,426 | 98.6% |
| Loop of 2025-08-06 | same | EgoNN C | 9,510 | 60 | 2 | 0 | 9,448 | 0.6% of 9,426 | 0.7% |
| Loop of 2025-08-06 | same | Scan Context A | 9,510 | 6,308 | 1,358 | 4 | 1,840 | 66.9% of 9,426 | 80.9% |
| Loop of 2025-08-06 | same | Scan Context B | 9,510 | 6,254 | 1,142 | 0 | 2,114 | 66.3% of 9,426 | 78.1% |
| Loop of 2025-08-06 | same | Scan Context C | 9,510 | 5,260 | 579 | 0 | 3,671 | 55.8% of 9,426 | 61.8% |
| Loop of 2025-08-06 | same | BTC A | 9,510 | 5,452 | 627 | 11 | 3,420 | 57.7% of 9,426 | 44.6% |
| Loop of 2025-08-06 | same | BTC B | 9,510 | 4,430 | 411 | 0 | 4,669 | 47.0% of 9,426 | 39.8% |
| Loop of 2025-08-06 | same | BTC C | 9,510 | 1,049 | 41 | 0 | 8,420 | 11.1% of 9,426 | 10.9% |
| Loop of 2024-12-04 | opposite | Ours (frozen) | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 100.0% |
| Loop of 2024-12-04 | opposite | BEVPlace++ A | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 100.0% |
| Loop of 2024-12-04 | opposite | BEVPlace++ B | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | BEVPlace++ C | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 100.0% |
| Loop of 2024-12-04 | opposite | EgoNN A | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 100.0% |
| Loop of 2024-12-04 | opposite | EgoNN B | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | EgoNN C | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | Scan Context A | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | Scan Context B | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | Scan Context C | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | BTC A | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | BTC B | 1 | 1 | 0 | 0 | 0 | 100.0% of 1 | 0.0% |
| Loop of 2024-12-04 | opposite | BTC C | 1 | 0 | 0 | 0 | 1 | 0.0% of 1 | 0.0% |
| Loop of 2024-12-04 | same | Ours (frozen) | 7,626 | 4,849 | 0 | 0 | 2,777 | 63.6% of 7,626 | 63.6% |
| Loop of 2024-12-04 | same | BEVPlace++ A | 7,626 | 3,324 | 544 | 1,001 | 2,757 | 43.6% of 7,626 | 47.4% |
| Loop of 2024-12-04 | same | BEVPlace++ B | 7,626 | 2,383 | 53 | 0 | 5,190 | 31.2% of 7,626 | 31.9% |
| Loop of 2024-12-04 | same | BEVPlace++ C | 7,626 | 3,304 | 511 | 843 | 2,968 | 43.3% of 7,626 | 47.0% |
| Loop of 2024-12-04 | same | EgoNN A | 7,626 | 6,380 | 59 | 1,133 | 54 | 83.7% of 7,626 | 83.9% |
| Loop of 2024-12-04 | same | EgoNN B | 7,626 | 187 | 0 | 0 | 7,439 | 2.5% of 7,626 | 2.5% |
| Loop of 2024-12-04 | same | EgoNN C | 7,626 | 23 | 0 | 0 | 7,603 | 0.3% of 7,626 | 0.3% |
| Loop of 2024-12-04 | same | Scan Context A | 7,626 | 3,205 | 104 | 1,356 | 2,961 | 42.0% of 7,626 | 43.4% |
| Loop of 2024-12-04 | same | Scan Context B | 7,626 | 742 | 9 | 0 | 6,875 | 9.7% of 7,626 | 9.8% |
| Loop of 2024-12-04 | same | Scan Context C | 7,626 | 1,080 | 14 | 34 | 6,498 | 14.2% of 7,626 | 14.3% |
| Loop of 2024-12-04 | same | BTC A | 7,626 | 1,353 | 6 | 0 | 6,267 | 17.7% of 7,626 | 10.9% |
| Loop of 2024-12-04 | same | BTC B | 7,626 | 1,380 | 7 | 0 | 6,239 | 18.1% of 7,626 | 10.9% |
| Loop of 2024-12-04 | same | BTC C | 7,626 | 766 | 0 | 0 | 6,860 | 10.0% of 7,626 | 7.7% |
| Farm loop | opposite | Ours (frozen) | 24 | 24 | 0 | 0 | 0 | 100.0% of 24 | 100.0% |
| Farm loop | opposite | BEVPlace++ A | 24 | 24 | 0 | 0 | 0 | 100.0% of 24 | 100.0% |
| Farm loop | opposite | BEVPlace++ B | 24 | 6 | 0 | 0 | 18 | 25.0% of 24 | 25.0% |
| Farm loop | opposite | BEVPlace++ C | 24 | 24 | 0 | 0 | 0 | 100.0% of 24 | 100.0% |
| Farm loop | opposite | EgoNN A | 24 | 24 | 0 | 0 | 0 | 100.0% of 24 | 100.0% |
| Farm loop | opposite | EgoNN B | 24 | 22 | 0 | 0 | 2 | 91.7% of 24 | 91.7% |
| Farm loop | opposite | EgoNN C | 24 | 0 | 0 | 0 | 24 | 0.0% of 24 | 0.0% |
| Farm loop | opposite | Scan Context A | 24 | 22 | 2 | 0 | 0 | 91.7% of 24 | 100.0% |
| Farm loop | opposite | Scan Context B | 24 | 0 | 0 | 0 | 24 | 0.0% of 24 | 0.0% |
| Farm loop | opposite | Scan Context C | 24 | 12 | 1 | 0 | 11 | 50.0% of 24 | 54.2% |
| Farm loop | opposite | BTC A | 24 | 9 | 0 | 0 | 15 | 37.5% of 24 | 29.2% |
| Farm loop | opposite | BTC B | 24 | 4 | 0 | 0 | 20 | 16.7% of 24 | 16.7% |
| Farm loop | opposite | BTC C | 24 | 4 | 0 | 0 | 20 | 16.7% of 24 | 16.7% |
| Farm loop | same | Ours (frozen) | 17,261 | 13,688 | 0 | 0 | 3,573 | 79.3% of 17,254 | 79.3% |
| Farm loop | same | BEVPlace++ A | 17,261 | 13,535 | 1,087 | 557 | 2,082 | 78.4% of 17,254 | 82.5% |
| Farm loop | same | BEVPlace++ B | 17,261 | 8,308 | 53 | 0 | 8,900 | 48.2% of 17,254 | 48.5% |
| Farm loop | same | BEVPlace++ C | 17,261 | 13,505 | 1,046 | 508 | 2,202 | 78.2% of 17,254 | 82.4% |
| Farm loop | same | EgoNN A | 17,261 | 13,961 | 46 | 142 | 3,112 | 80.9% of 17,254 | 80.1% |
| Farm loop | same | EgoNN B | 17,261 | 9,949 | 0 | 0 | 7,312 | 57.7% of 17,254 | 57.6% |
| Farm loop | same | EgoNN C | 17,261 | 294 | 0 | 0 | 16,967 | 1.7% of 17,254 | 1.7% |
| Farm loop | same | Scan Context A | 17,261 | 10,504 | 862 | 1,560 | 4,335 | 60.9% of 17,254 | 64.6% |
| Farm loop | same | Scan Context B | 17,261 | 0 | 0 | 0 | 17,261 | 0.0% of 17,254 | 0.0% |
| Farm loop | same | Scan Context C | 17,261 | 8,145 | 470 | 553 | 8,093 | 47.2% of 17,254 | 49.2% |
| Farm loop | same | BTC A | 17,261 | 2,881 | 7 | 4 | 14,369 | 16.7% of 17,254 | 12.4% |
| Farm loop | same | BTC B | 17,261 | 1,662 | 1 | 0 | 15,598 | 9.6% of 17,254 | 8.2% |
| Farm loop | same | BTC C | 17,261 | 2,146 | 2 | 2 | 15,111 | 12.4% of 17,254 | 10.3% |
| Loop of 2025-07-18 | same | Ours (frozen) | 11,189 | 9,108 | 1,404 | 0 | 677 | 81.4% of 11,188 | 93.9% |
| Loop of 2025-07-18 | same | BEVPlace++ A | 11,189 | 9,448 | 1,705 | 0 | 36 | 84.4% of 11,188 | 99.5% |
| Loop of 2025-07-18 | same | BEVPlace++ B | 11,189 | 9,449 | 1,705 | 0 | 35 | 84.5% of 11,188 | 99.5% |
| Loop of 2025-07-18 | same | BEVPlace++ C | 11,189 | 9,447 | 1,705 | 0 | 37 | 84.4% of 11,188 | 99.5% |
| Loop of 2025-07-18 | same | EgoNN A | 11,189 | 9,458 | 1,699 | 0 | 32 | 84.5% of 11,188 | 99.6% |
| Loop of 2025-07-18 | same | EgoNN B | 11,189 | 9,459 | 1,699 | 0 | 31 | 84.5% of 11,188 | 99.6% |
| Loop of 2025-07-18 | same | EgoNN C | 11,189 | 342 | 45 | 0 | 10,802 | 3.1% of 11,188 | 3.5% |
| Loop of 2025-07-18 | same | Scan Context A | 11,189 | 8,453 | 2,529 | 115 | 92 | 75.6% of 11,188 | 97.9% |
| Loop of 2025-07-18 | same | Scan Context B | 11,189 | 3,997 | 811 | 0 | 6,381 | 35.7% of 11,188 | 43.0% |
| Loop of 2025-07-18 | same | Scan Context C | 11,189 | 7,828 | 2,056 | 2 | 1,303 | 70.0% of 11,188 | 88.3% |
| Loop of 2025-07-18 | same | BTC A | 11,189 | 2,404 | 243 | 5 | 8,537 | 21.5% of 11,188 | 19.3% |
| Loop of 2025-07-18 | same | BTC B | 11,189 | 1,905 | 187 | 0 | 9,097 | 17.0% of 11,188 | 15.8% |
| Loop of 2025-07-18 | same | BTC C | 11,189 | 1,333 | 117 | 0 | 9,739 | 11.9% of 11,188 | 11.2% |
| Freeway | opposite | Ours (frozen) | 9,430 | 1,568 | 0 | 0 | 7,862 | 88.9% of 370 | 88.9% |
| Freeway | opposite | BEVPlace++ A | 9,430 | 408 | 3 | 148 | 8,871 | 67.6% of 370 | 56.2% |
| Freeway | opposite | BEVPlace++ B | 9,430 | 118 | 1 | 0 | 9,311 | 30.3% of 370 | 28.4% |
| Freeway | opposite | BEVPlace++ C | 9,430 | 398 | 3 | 106 | 8,923 | 66.8% of 370 | 55.9% |
| Freeway | opposite | EgoNN A | 9,430 | 301 | 4 | 64 | 9,061 | 37.8% of 370 | 34.9% |
| Freeway | opposite | EgoNN B | 9,430 | 58 | 0 | 0 | 9,372 | 12.2% of 370 | 11.9% |
| Freeway | opposite | EgoNN C | 9,430 | 0 | 0 | 0 | 9,430 | 0.0% of 370 | 0.0% |
| Freeway | opposite | Scan Context A | 9,430 | 12 | 45 | 104 | 9,269 | 3.2% of 370 | 14.3% |
| Freeway | opposite | Scan Context B | 9,430 | 7 | 0 | 0 | 9,423 | 1.9% of 370 | 1.9% |
| Freeway | opposite | Scan Context C | 9,430 | 5 | 0 | 0 | 9,425 | 1.4% of 370 | 1.4% |
| Freeway | opposite | BTC A | 9,430 | not run | | | | | |
| Freeway | opposite | BTC B | 9,430 | not run | | | | | |
| Freeway | opposite | BTC C | 9,430 | not run | | | | | |
| Freeway | same | Ours (frozen) | 9,466 | 8,932 | 0 | 0 | 534 | 94.9% of 9,334 | 94.9% |
| Freeway | same | BEVPlace++ A | 9,466 | 6,258 | 260 | 99 | 2,849 | 66.8% of 9,334 | 63.4% |
| Freeway | same | BEVPlace++ B | 9,466 | 4,117 | 33 | 0 | 5,316 | 44.1% of 9,334 | 43.7% |
| Freeway | same | BEVPlace++ C | 9,466 | 6,204 | 246 | 75 | 2,941 | 66.2% of 9,334 | 63.1% |
| Freeway | same | EgoNN A | 9,466 | 9,297 | 2 | 0 | 167 | 99.0% of 9,334 | 97.6% |
| Freeway | same | EgoNN B | 9,466 | 7,277 | 2 | 0 | 2,187 | 77.7% of 9,334 | 77.1% |
| Freeway | same | EgoNN C | 9,466 | 28 | 0 | 0 | 9,438 | 0.3% of 9,334 | 0.3% |
| Freeway | same | Scan Context A | 9,466 | 4,486 | 204 | 9 | 4,767 | 48.1% of 9,334 | 50.2% |
| Freeway | same | Scan Context B | 9,466 | 1,841 | 12 | 0 | 7,613 | 19.7% of 9,334 | 19.9% |
| Freeway | same | Scan Context C | 9,466 | 1,156 | 2 | 0 | 8,308 | 12.4% of 9,334 | 12.4% |
| Freeway | same | BTC A | 9,466 | not run | | | | | |
| Freeway | same | BTC B | 9,466 | not run | | | | | |
| Freeway | same | BTC C | 9,466 | not run | | | | | |
| Farm control (freeway map) | opposite | Ours (frozen) | 3,830 | 33 | 0 | 0 | 3,797 | 100.0% of 9 | 100.0% |
| Farm control (freeway map) | opposite | BEVPlace++ A | 3,830 | 10 | 0 | 0 | 3,820 | 66.7% of 9 | 66.7% |
| Farm control (freeway map) | opposite | BEVPlace++ B | 3,830 | 1 | 0 | 0 | 3,829 | 11.1% of 9 | 11.1% |
| Farm control (freeway map) | opposite | BEVPlace++ C | 3,830 | 9 | 0 | 0 | 3,821 | 66.7% of 9 | 66.7% |
| Farm control (freeway map) | opposite | EgoNN A | 3,830 | 13 | 0 | 40 | 3,777 | 88.9% of 9 | 88.9% |
| Farm control (freeway map) | opposite | EgoNN B | 3,830 | 5 | 0 | 0 | 3,825 | 55.6% of 9 | 55.6% |
| Farm control (freeway map) | opposite | EgoNN C | 3,830 | 0 | 0 | 0 | 3,830 | 0.0% of 9 | 0.0% |
| Farm control (freeway map) | opposite | Scan Context A | 3,830 | 4 | 2 | 3 | 3,821 | 44.4% of 9 | 66.7% |
| Farm control (freeway map) | opposite | Scan Context B | 3,830 | 4 | 0 | 0 | 3,826 | 44.4% of 9 | 44.4% |
| Farm control (freeway map) | opposite | Scan Context C | 3,830 | 3 | 0 | 0 | 3,827 | 33.3% of 9 | 33.3% |
| Farm control (freeway map) | opposite | BTC A | 3,830 | not run | | | | | |
| Farm control (freeway map) | opposite | BTC B | 3,830 | not run | | | | | |
| Farm control (freeway map) | opposite | BTC C | 3,830 | not run | | | | | |
| Farm control (freeway map) | same | Ours (frozen) | 1,925 | 88 | 0 | 0 | 1,837 | 100.0% of 53 | 100.0% |
| Farm control (freeway map) | same | BEVPlace++ A | 1,925 | 55 | 0 | 0 | 1,870 | 92.5% of 53 | 90.6% |
| Farm control (freeway map) | same | BEVPlace++ B | 1,925 | 34 | 0 | 0 | 1,891 | 64.2% of 53 | 64.2% |
| Farm control (freeway map) | same | BEVPlace++ C | 1,925 | 55 | 0 | 0 | 1,870 | 92.5% of 53 | 90.6% |
| Farm control (freeway map) | same | EgoNN A | 1,925 | 63 | 0 | 54 | 1,808 | 96.2% of 53 | 96.2% |
| Farm control (freeway map) | same | EgoNN B | 1,925 | 29 | 0 | 0 | 1,896 | 50.9% of 53 | 50.9% |
| Farm control (freeway map) | same | EgoNN C | 1,925 | 0 | 0 | 0 | 1,925 | 0.0% of 53 | 0.0% |
| Farm control (freeway map) | same | Scan Context A | 1,925 | 40 | 8 | 4 | 1,873 | 75.5% of 53 | 90.6% |
| Farm control (freeway map) | same | Scan Context B | 1,925 | 36 | 5 | 0 | 1,884 | 67.9% of 53 | 77.4% |
| Farm control (freeway map) | same | Scan Context C | 1,925 | 31 | 1 | 0 | 1,893 | 58.5% of 53 | 60.4% |
| Farm control (freeway map) | same | BTC A | 1,925 | not run | | | | | |
| Farm control (freeway map) | same | BTC B | 1,925 | not run | | | | | |
| Farm control (freeway map) | same | BTC C | 1,925 | not run | | | | | |

### Compact: recall (map within 5 m) / wrong answers

| Route | Direction | Positives | Ours (frozen) | BEVPlace++ A | BEVPlace++ B | BEVPlace++ C | EgoNN A | EgoNN B | EgoNN C | Scan Context A | Scan Context B | Scan Context C | BTC A | BTC B | BTC C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Short road | opposite | 253 | 100.0 / 1 | 91.7 / 25 | 83.0 / 0 | 91.7 / 13 | 62.1 / 553 | 0.0 / 0 | 0.0 / 0 | 1.6 / 611 | 0.0 / 0 | 0.0 / 10 | 22.1 / 0 | 33.6 / 0 | 1.6 / 0 |
| Short road | same | 1,343 | 57.7 / 0 | 64.0 / 317 | 59.7 / 0 | 63.7 / 291 | 76.6 / 216 | 0.9 / 0 | 8.7 / 112 | 67.7 / 342 | 0.0 / 0 | 57.5 / 342 | 26.9 / 0 | 27.6 / 0 | 18.6 / 0 |
| Glen Shields, dev (4 drives) | opposite | 234 | 90.6 / 0 | 79.1 / 0 | 68.8 / 0 | 75.2 / 0 | 96.6 / 0 | 85.0 / 0 | 0.0 / 0 | 55.1 / 0 | 53.8 / 0 | 21.4 / 0 | 6.8 / 0 | 6.4 / 0 | 1.3 / 0 |
| Glen Shields, dev (4 drives) | same | 4,375 | 94.8 / 3 | 79.3 / 0 | 74.8 / 0 | 78.0 / 0 | 94.4 / 0 | 90.6 / 0 | 0.0 / 0 | 56.4 / 0 | 56.2 / 0 | 30.2 / 0 | 30.5 / 0 | 24.9 / 0 | 6.1 / 0 |
| Glen Shields, other (29 drives) | opposite | 2,418 | 83.5 / 1 | 73.0 / 3 | 63.9 / 0 | 70.0 / 3 | 97.8 / 1 | 90.1 / 0 | 0.0 / 0 | 62.0 / 7 | 61.1 / 0 | 30.7 / 0 | 6.1 / 0 | 5.3 / 0 | 1.4 / 0 |
| Glen Shields, other (29 drives) | same | 17,284 | 92.9 / 5 | 82.1 / 0 | 77.5 / 0 | 80.7 / 0 | 98.7 / 2 | 97.0 / 0 | 0.0 / 0 | 76.8 / 19 | 76.6 / 0 | 50.1 / 0 | 28.5 / 3 | 23.3 / 0 | 5.5 / 0 |
| Loop of 2025-08-06 | opposite | 48 | 91.7 / 0 | 91.7 / 0 | 91.7 / 0 | 91.7 / 0 | 89.6 / 0 | 89.6 / 0 | 0.0 / 0 | 70.8 / 0 | 70.8 / 0 | 66.7 / 0 | 60.4 / 0 | 41.7 / 0 | 2.1 / 0 |
| Loop of 2025-08-06 | same | 9,426 | 88.0 / 0 | 81.7 / 0 | 83.8 / 0 | 81.3 / 0 | 87.9 / 0 | 87.9 / 0 | 0.6 / 0 | 66.9 / 4 | 66.3 / 0 | 55.8 / 0 | 57.7 / 11 | 47.0 / 0 | 11.1 / 0 |
| Loop of 2024-12-04 | opposite | 1 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 0.0 / 0 | 100.0 / 0 | 100.0 / 0 | 0.0 / 0 |
| Loop of 2024-12-04 | same | 7,626 | 63.6 / 0 | 43.6 / 1001 | 31.2 / 0 | 43.3 / 843 | 83.7 / 1133 | 2.5 / 0 | 0.3 / 0 | 42.0 / 1356 | 9.7 / 0 | 14.2 / 34 | 17.7 / 0 | 18.1 / 0 | 10.0 / 0 |
| Farm loop | opposite | 24 | 100.0 / 0 | 100.0 / 0 | 25.0 / 0 | 100.0 / 0 | 100.0 / 0 | 91.7 / 0 | 0.0 / 0 | 91.7 / 0 | 0.0 / 0 | 50.0 / 0 | 37.5 / 0 | 16.7 / 0 | 16.7 / 0 |
| Farm loop | same | 17,254 | 79.3 / 0 | 78.4 / 557 | 48.2 / 0 | 78.2 / 508 | 80.9 / 142 | 57.7 / 0 | 1.7 / 0 | 60.9 / 1560 | 0.0 / 0 | 47.2 / 553 | 16.7 / 4 | 9.6 / 0 | 12.4 / 2 |
| Loop of 2025-07-18 | same | 11,188 | 81.4 / 0 | 84.4 / 0 | 84.5 / 0 | 84.4 / 0 | 84.5 / 0 | 84.5 / 0 | 3.1 / 0 | 75.6 / 115 | 35.7 / 0 | 70.0 / 2 | 21.5 / 5 | 17.0 / 0 | 11.9 / 0 |
| Freeway | opposite | 370 | 88.9 / 0 | 67.6 / 148 | 30.3 / 0 | 66.8 / 106 | 37.8 / 64 | 12.2 / 0 | 0.0 / 0 | 3.2 / 104 | 1.9 / 0 | 1.4 / 0 | not run | not run | not run |
| Freeway | same | 9,334 | 94.9 / 0 | 66.8 / 99 | 44.1 / 0 | 66.2 / 75 | 99.0 / 0 | 77.7 / 0 | 0.3 / 0 | 48.1 / 9 | 19.7 / 0 | 12.4 / 0 | not run | not run | not run |
| Farm control (freeway map) | opposite | 9 | 100.0 / 0 | 66.7 / 0 | 11.1 / 0 | 66.7 / 0 | 88.9 / 40 | 55.6 / 0 | 0.0 / 0 | 44.4 / 3 | 44.4 / 0 | 33.3 / 0 | not run | not run | not run |
| Farm control (freeway map) | same | 53 | 100.0 / 0 | 92.5 / 0 | 64.2 / 0 | 92.5 / 0 | 96.2 / 54 | 50.9 / 0 | 0.0 / 0 | 75.5 / 4 | 67.9 / 0 | 58.5 / 0 | not run | not run | not run |

### Fall-off: found % by distance to the map drive (wrong answers in brackets)

| Route | Direction | Distance (m) | Queries | Ours (frozen) | BEVPlace++ A | BEVPlace++ B | BEVPlace++ C | EgoNN A | EgoNN B | EgoNN C | Scan Context A | Scan Context B | Scan Context C | BTC A | BTC B | BTC C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Short road | opposite | 0-5 | 253 | 100.0 (0) | 91.7 (0) | 83.0 (0) | 91.7 (0) | 62.1 (0) | 0.0 (0) | 0.0 (0) | 1.6 (0) | 0.0 (0) | 0.0 (0) | 22.1 (0) | 33.6 (0) | 1.6 (0) |
| Short road | opposite | 5-15 | 424 | 65.8 (1) | 35.8 (0) | 25.9 (0) | 35.4 (0) | 41.0 (7) | 0.0 (0) | 0.0 (0) | 0.0 (73) | 0.0 (0) | 0.0 (0) | 12.7 (0) | 15.6 (0) | 0.7 (0) |
| Short road | opposite | 15-30 | 740 | 12.2 (0) | 0.4 (25) | 0.0 (0) | 0.4 (13) | 1.4 (546) | 0.0 (0) | 0.0 (0) | 0.0 (538) | 0.0 (0) | 0.0 (10) | 1.8 (0) | 3.4 (0) | 0.0 (0) |
| Short road | opposite | 30-50 | 75 | 6.7 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 1.3 (0) | 4.0 (0) | 0.0 (0) |
| Short road | same | 0-5 | 1,343 | 57.7 (0) | 64.0 (317) | 59.7 (0) | 63.7 (291) | 76.6 (216) | 0.9 (0) | 8.7 (112) | 67.7 (342) | 0.0 (0) | 57.5 (342) | 26.9 (0) | 27.6 (0) | 18.6 (0) |
| Glen Shields, dev (4 drives) | opposite | 0-5 | 234 | 90.6 (0) | 79.1 (0) | 68.8 (0) | 75.2 (0) | 96.6 (0) | 85.0 (0) | 0.0 (0) | 55.1 (0) | 53.8 (0) | 21.4 (0) | 6.8 (0) | 6.4 (0) | 1.3 (0) |
| Glen Shields, dev (4 drives) | same | 0-5 | 4,375 | 94.8 (0) | 79.3 (0) | 74.8 (0) | 78.0 (0) | 94.4 (0) | 90.6 (0) | 0.0 (0) | 56.4 (0) | 56.2 (0) | 30.2 (0) | 30.5 (0) | 24.9 (0) | 6.1 (0) |
| Glen Shields, dev (4 drives) | same | 5-15 | 28 | 64.3 (0) | 78.6 (0) | 71.4 (0) | 78.6 (0) | 42.9 (0) | 39.3 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) |
| Glen Shields, dev (4 drives) | same | 15-30 | 3 | 66.7 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) |
| Glen Shields, dev (4 drives) | same | 30-50 | 4 | 25.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) |
| Glen Shields, other (29 drives) | opposite | 0-5 | 2,418 | 83.5 (0) | 73.0 (0) | 63.9 (0) | 70.0 (0) | 97.8 (0) | 90.1 (0) | 0.0 (0) | 62.0 (2) | 61.1 (0) | 30.7 (0) | 6.1 (0) | 5.3 (0) | 1.4 (0) |
| Glen Shields, other (29 drives) | opposite | 5-15 | 84 | 98.8 (0) | 8.3 (0) | 2.4 (0) | 4.8 (0) | 25.0 (0) | 13.1 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 25.0 (0) | 15.5 (0) | 1.2 (0) |
| Glen Shields, other (29 drives) | opposite | 15-30 | 238 | 95.4 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 4.2 (0) | 0.8 (0) | 0.0 (0) | 0.0 (3) | 0.0 (0) | 0.0 (0) | 15.1 (0) | 10.9 (0) | 0.0 (0) |
| Glen Shields, other (29 drives) | opposite | 30-50 | 67 | 71.6 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 1.5 (0) | 0.0 (0) | 0.0 (0) |
| Glen Shields, other (29 drives) | same | 0-5 | 17,284 | 92.9 (0) | 82.1 (0) | 77.5 (0) | 80.7 (0) | 98.7 (0) | 97.0 (0) | 0.0 (0) | 76.8 (7) | 76.6 (0) | 50.1 (0) | 28.5 (3) | 23.3 (0) | 5.5 (0) |
| Glen Shields, other (29 drives) | same | 5-15 | 166 | 59.0 (0) | 45.8 (0) | 37.3 (0) | 42.2 (0) | 38.6 (0) | 31.9 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 10.8 (0) | 4.8 (0) | 0.0 (0) |
| Glen Shields, other (29 drives) | same | 15-30 | 59 | 93.2 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 1.7 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 37.3 (0) | 16.9 (0) | 0.0 (0) |
| Glen Shields, other (29 drives) | same | 30-50 | 165 | 83.6 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 3.0 (0) | 1.8 (0) | 0.0 (0) |
| Loop of 2025-08-06 | opposite | 0-5 | 48 | 91.7 (0) | 91.7 (0) | 91.7 (0) | 91.7 (0) | 89.6 (0) | 89.6 (0) | 0.0 (0) | 70.8 (0) | 70.8 (0) | 66.7 (0) | 60.4 (0) | 41.7 (0) | 2.1 (0) |
| Loop of 2025-08-06 | same | 0-5 | 9,426 | 88.0 (0) | 81.7 (0) | 83.8 (0) | 81.3 (0) | 87.9 (0) | 87.9 (0) | 0.6 (0) | 66.9 (4) | 66.3 (0) | 55.8 (0) | 57.7 (11) | 47.0 (0) | 11.1 (0) |
| Loop of 2025-08-06 | same | 5-15 | 84 | 21.4 (0) | 16.7 (0) | 17.9 (0) | 16.7 (0) | 21.4 (0) | 21.4 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 10.7 (0) | 4.8 (0) | 0.0 (0) |
| Loop of 2024-12-04 | opposite | 0-5 | 1 | 100.0 (0) | 100.0 (0) | 0.0 (0) | 100.0 (0) | 100.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 100.0 (0) | 100.0 (0) | 0.0 (0) |
| Loop of 2024-12-04 | same | 0-5 | 7,626 | 63.6 (0) | 43.6 (1001) | 31.2 (0) | 43.3 (843) | 83.7 (1133) | 2.5 (0) | 0.3 (0) | 42.0 (1356) | 9.7 (0) | 14.2 (34) | 17.7 (0) | 18.1 (0) | 10.0 (0) |
| Farm loop | opposite | 0-5 | 24 | 100.0 (0) | 100.0 (0) | 25.0 (0) | 100.0 (0) | 100.0 (0) | 91.7 (0) | 0.0 (0) | 91.7 (0) | 0.0 (0) | 50.0 (0) | 37.5 (0) | 16.7 (0) | 16.7 (0) |
| Farm loop | same | 0-5 | 17,254 | 79.3 (0) | 78.4 (557) | 48.2 (0) | 78.2 (508) | 80.9 (142) | 57.7 (0) | 1.7 (0) | 60.9 (1560) | 0.0 (0) | 47.2 (553) | 16.7 (4) | 9.6 (0) | 12.4 (2) |
| Farm loop | same | 5-15 | 7 | 100.0 (0) | 85.7 (0) | 0.0 (0) | 85.7 (0) | 85.7 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 57.1 (0) | 28.6 (0) | 42.9 (0) |
| Loop of 2025-07-18 | same | 0-5 | 11,188 | 81.4 (0) | 84.4 (0) | 84.5 (0) | 84.4 (0) | 84.5 (0) | 84.5 (0) | 3.1 (0) | 75.6 (115) | 35.7 (0) | 70.0 (2) | 21.5 (5) | 17.0 (0) | 11.9 (0) |
| Loop of 2025-07-18 | same | 5-15 | 1 | 100.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) |
| Freeway | opposite | 0-5 | 370 | 88.9 (0) | 67.6 (0) | 30.3 (0) | 66.8 (0) | 37.8 (0) | 12.2 (0) | 0.0 (0) | 3.2 (1) | 1.9 (0) | 1.4 (0) | not run | not run | not run |
| Freeway | opposite | 5-15 | 652 | 92.3 (0) | 23.3 (0) | 0.9 (0) | 22.4 (0) | 12.7 (3) | 1.8 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Freeway | opposite | 15-30 | 1,477 | 32.7 (0) | 0.4 (2) | 0.0 (0) | 0.3 (1) | 3.6 (20) | 0.1 (0) | 0.0 (0) | 0.0 (12) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Freeway | opposite | 30-50 | 6,546 | 2.4 (0) | 0.0 (146) | 0.0 (0) | 0.0 (105) | 0.4 (40) | 0.0 (0) | 0.0 (0) | 0.0 (91) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Freeway | same | 0-5 | 9,334 | 94.9 (0) | 66.8 (99) | 44.1 (0) | 66.2 (75) | 99.0 (0) | 77.7 (0) | 0.3 (0) | 48.1 (9) | 19.7 (0) | 12.4 (0) | not run | not run | not run |
| Freeway | same | 5-15 | 88 | 80.7 (0) | 27.3 (0) | 3.4 (0) | 27.3 (0) | 68.2 (0) | 28.4 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Freeway | same | 15-30 | 4 | 100.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 25.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | opposite | 0-5 | 9 | 100.0 (0) | 66.7 (0) | 11.1 (0) | 66.7 (0) | 88.9 (0) | 55.6 (0) | 0.0 (0) | 44.4 (0) | 44.4 (0) | 33.3 (0) | not run | not run | not run |
| Farm control (freeway map) | opposite | 5-15 | 15 | 100.0 (0) | 26.7 (0) | 0.0 (0) | 20.0 (0) | 13.3 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | opposite | 15-30 | 13 | 69.2 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 23.1 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | opposite | 30-50 | 10 | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | same | 0-5 | 53 | 100.0 (0) | 92.5 (0) | 64.2 (0) | 92.5 (0) | 96.2 (0) | 50.9 (0) | 0.0 (0) | 75.5 (0) | 67.9 (0) | 58.5 (0) | not run | not run | not run |
| Farm control (freeway map) | same | 5-15 | 15 | 100.0 (0) | 40.0 (0) | 0.0 (0) | 40.0 (0) | 53.3 (0) | 13.3 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | same | 15-30 | 22 | 90.9 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 18.2 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |
| Farm control (freeway map) | same | 30-50 | 13 | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | 0.0 (0) | not run | not run | not run |

### False answers where the place is not in the map

| Set | Direction | Method | Queries | Answers | Found | Wrong |
|---|---|---|---|---|---|---|
| Farm control (freeway map) | opposite | Ours (frozen) | 3,830 | 33 | 33 | 0 |
| Farm control (freeway map) | opposite | BEVPlace++ A | 3,830 | 10 | 10 | 0 |
| Farm control (freeway map) | opposite | BEVPlace++ B | 3,830 | 1 | 1 | 0 |
| Farm control (freeway map) | opposite | BEVPlace++ C | 3,830 | 9 | 9 | 0 |
| Farm control (freeway map) | opposite | EgoNN A | 3,830 | 53 | 13 | 40 |
| Farm control (freeway map) | opposite | EgoNN B | 3,830 | 5 | 5 | 0 |
| Farm control (freeway map) | opposite | EgoNN C | 3,830 | 0 | 0 | 0 |
| Farm control (freeway map) | opposite | Scan Context A | 3,830 | 9 | 4 | 3 |
| Farm control (freeway map) | opposite | Scan Context B | 3,830 | 4 | 4 | 0 |
| Farm control (freeway map) | opposite | Scan Context C | 3,830 | 3 | 3 | 0 |
| Farm control (freeway map) | same | Ours (frozen) | 1,925 | 88 | 88 | 0 |
| Farm control (freeway map) | same | BEVPlace++ A | 1,925 | 55 | 55 | 0 |
| Farm control (freeway map) | same | BEVPlace++ B | 1,925 | 34 | 34 | 0 |
| Farm control (freeway map) | same | BEVPlace++ C | 1,925 | 55 | 55 | 0 |
| Farm control (freeway map) | same | EgoNN A | 1,925 | 117 | 63 | 54 |
| Farm control (freeway map) | same | EgoNN B | 1,925 | 29 | 29 | 0 |
| Farm control (freeway map) | same | EgoNN C | 1,925 | 0 | 0 | 0 |
| Farm control (freeway map) | same | Scan Context A | 1,925 | 52 | 40 | 4 |
| Farm control (freeway map) | same | Scan Context B | 1,925 | 41 | 36 | 0 |
| Farm control (freeway map) | same | Scan Context C | 1,925 | 32 | 31 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | Ours (frozen) | 4,128 | 1 | 0 | 1 |
| Glen Shields, more than 200 m from the map route | opposite | BEVPlace++ A | 4,128 | 3 | 0 | 3 |
| Glen Shields, more than 200 m from the map route | opposite | BEVPlace++ B | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | BEVPlace++ C | 4,128 | 3 | 0 | 3 |
| Glen Shields, more than 200 m from the map route | opposite | EgoNN A | 4,128 | 1 | 0 | 1 |
| Glen Shields, more than 200 m from the map route | opposite | EgoNN B | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | EgoNN C | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | Scan Context A | 4,128 | 2 | 0 | 2 |
| Glen Shields, more than 200 m from the map route | opposite | Scan Context B | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | Scan Context C | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | BTC A | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | BTC B | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | opposite | BTC C | 4,128 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | Ours (frozen) | 5,938 | 8 | 0 | 8 |
| Glen Shields, more than 200 m from the map route | same | BEVPlace++ A | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | BEVPlace++ B | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | BEVPlace++ C | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | EgoNN A | 5,938 | 1 | 0 | 1 |
| Glen Shields, more than 200 m from the map route | same | EgoNN B | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | EgoNN C | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | Scan Context A | 5,938 | 12 | 0 | 12 |
| Glen Shields, more than 200 m from the map route | same | Scan Context B | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | Scan Context C | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | BTC A | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | BTC B | 5,938 | 0 | 0 | 0 |
| Glen Shields, more than 200 m from the map route | same | BTC C | 5,938 | 0 | 0 | 0 |
