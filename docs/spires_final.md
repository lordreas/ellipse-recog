# Final design on Oxford Spires: hand-held LiDAR against the TLS map (2026-12-29)

Question: how does the final design (the engine and the decision of the cars) do on a third domain, a hand-held
Hesai QT64 localised against a survey-scanner (TLS) map, and where does it lose?

Status: done on the tuning and validation sequences; Bodleian Library scored once (section 7). No engine change. The
calibrated third test is applied offline to the engine outputs (branch `feat/f-calibrated` will hold it in the
engine). Blenheim Palace and New College were not opened, listed, loaded or counted.

## 1. Terms

- **Query**: one per 2 m of travel of a hand-held sequence. **1 s submap**: the scans of the last second joined by
  scan-to-scan GICP (generalised iterative closest point). **Single raw scan**: one scan, de-skewed.
- **TLS map**: landmarks of virtual 1 s submaps (single-scan map: virtual scans) of the TLS cloud, seen from
  viewpoints on a 5 m grid, merged by the map builder (docs/spires_tls_bench.md section 11.1).
- **Front-end C**: objects (tag 0) and top-view corners (tag 1) of the levelled cloud (IMU gravity), as the stored
  rows of docs/spires_tls_bench.md.
- **ours_uf**: the final design of the cars, single view: engine `ours_uf_car` of
  `configs/lidar_benchmarks/unified.toml` (triples, gravity vote, list of 50, finer lookup index, count check at
  0.3 m, pick among the first 5). **ours_ufa**: the same with earlier views: the 1 s submaps at 10, 20, ..., 60 m of
  walk odometry behind the query (objects and the 64 strongest corners each, at most 2,000 landmarks).
- **s, g, o**: excess count of the pick, lead over the best other place more than 5 m away, excess count over the
  objects only. **S, G, O** = -log10 of the tail probability of s, g, o under the map's views. **F** = Fisher
  combination of S and O. **Fc** = -log10 of the tail probability of F under the map's views (calibrated third test).
- **Decision**: answer iff S >= 3, G >= 3 and Fc >= 3 (eps = 1e-3 for all three tests). Score for recall:
  min(S, G, Fc).
- **TP** (true positive): answer within 2 m and 5 deg of the truth. **FP** (false positive): every other answer.
  **Wrong place**: FP with a position error above 15 m. **Control**: a query against the map of another site; every
  answer there is an FP. **R100**: recall (TP / own queries) at the largest threshold with no FP (own and control
  queries together).
- **Split**: tuning (Christ Church 02, 03; Keble College 02, 03, 04; Observatory Quarter 01; 1,294 queries),
  validation (Christ Church 05, Keble College 05, Observatory Quarter 02; 928), Bodleian Library 02 (333; opened
  once on 2026-12-03; nothing chosen on it).

## 2. How the numbers were made

- Query landmarks: the stored caches of the bench (`data/work/demos/spires_tls/lm/{objects,topview@r03}/{sub,scan}`),
  the same files as the stored rows. Maps: the stored TLS maps (`cand/maps/<site>-objects+topview@r03-v5{sub,scan}`),
  copied to `/media/leonard/T9/ellipse-recog/spires_final/w/maps/` so that the engine caches are written there.
- Engine run (`scripts/spires/final_spires.py queries`): every query against its own site map and against both other
  development site maps (controls); per query s, g, o, the pick pose and the list of 50. The decision is applied
  offline (`scripts/spires/final_spires_eval.py`, `MapStat` copied from `exp/f-from-map:scripts/proof/f_from_map.py`).
- Check: with two tests (S, G) the single-view tuning row is 812 / 1 / 0 (TP / FP / wrong), equal to the map-null row
  of docs/map_null.md section 4 (812 / 1 / 0), made with the earlier engine and the same views.
- Chain: `scripts/spires/final_chain.sh` (GPU lock of the main checkout, shared per job; timing under the exclusive
  lock). Outputs: `/media/leonard/T9/ellipse-recog/spires_final/` (`runs/`, `stats/`, `tables/tables.md` with every
  per-site table, `tables/tables_bod.md`, `timing/chain.csv`).

## 3. Map statistics of a TLS map (design decision)

### 3.1 Single views (no design decision)

A view = the map landmarks that one viewpoint's virtual submap observed, in the viewpoint frame, run as a query
against the same map. This is the car form (map keyframe = viewpoint) and the form of docs/map_null.md section 1.
Exclusion radius 30 m around the viewpoint; the first 5 remaining hypotheses give the view's wrong pick. Views: 359 /
217 / 134 (Christ Church / Keble College / Observatory Quarter), 538 (Bodleian). Single-scan map: the same with the
virtual-scan map (358 / 217 / 134 views with a result).

### 3.2 Accumulated views (design decision, flagged)

The car accumulated view = the raw detections of a map keyframe and of its earlier keyframes at 10-60 m of the drive.
A TLS map has no drive order. Options:

1. Single-view statistics for the accumulated query. Wrong: the accumulated query has 4-5 times more landmarks, so
   its wrong-place counts are higher than the views'.
2. Earlier views from the hand-held trajectories of the site. Not map-only (uses another sequence and its truth).
3. **Virtual walk on the viewpoint grid (taken; closest to the car maps).** From each viewpoint, walk back over grid
   nodes 5 m apart on the same floor (height step below 1.5 m): straight while the next node exists, else turn left
   or right; no node twice; at most 60 m. Of the four start directions the longest walk is kept. The earlier views
   are the nodes at 10, 20, ..., 60 m. Each view = the raw detections of the viewpoint (all) and of its earlier views
   (objects and the 64 strongest corners), at most 2,000. Exclusion: 30 m around any node of the window. Map only.

Earlier views per viewpoint (median): Christ Church 6, Keble College 6, Observatory Quarter 2 (40 of 134 viewpoints
have none), Bodleian 6. Consequence (section 6.2): the views of Observatory Quarter are too light, the views of
Christ Church too heavy.

### 3.3 Levels that the maps give (eps 1e-3)

| Map | views | level of s | level of g | level of F (Fc = 3) |
|---|---|---|---|---|
| Christ Church, submap, single | 359 | 39.9 | 20.5 | 3.54 |
| Keble College, submap, single | 217 | 17.5 | 11.0 | 2.95 |
| Observatory Quarter, submap, single | 134 | 15.3 | 12.0 | 3.60 |
| Christ Church, submap, accumulated | 359 | 117.4 | 58.6 | 3.95 |
| Keble College, submap, accumulated | 217 | 39.2 | 28.7 | 3.83 |
| Observatory Quarter, submap, accumulated | 134 | 22.3 | 14.0 | 4.14 |
| Christ Church, scan, single | 358 | 29.0 | 8.7 | 3.05 |
| Keble College, scan, single | 217 | 15.4 | 9.1 | 3.28 |
| Observatory Quarter, scan, single | 134 | 10.4 | 5.9 | 5.21 |

No view of any map passes S and G at its own wrong pick.

## 4. Values specific to Spires

Every value below was fixed by the stored Spires work on the tuning sites or is a property of the sensor or the
data; nothing was tuned here.

| Value | Spires | Cars | Source |
|---|---|---|---|
| Query cloud | 1 s submap, scan-to-scan GICP (0.25 m down-sampling, 1 m correspondence) | one scan | docs/spires_tls_bench.md 2 |
| Levelling | IMU gravity (0.5 s window) | none (car scans level) | bench |
| Top-view corners | `min_response` 0.3 (tuned on the bench, tuning sites) | default | bench section 4 |
| Objects | the frozen car values (footprint 4 m, extent 0.25 m, 6 points, range 100 m) | same | bench |
| TLS map | 0.05 m thinning; viewpoints on a 5 m grid, 1.6 m above a floor with 2.2 m free space (0.5 m column); virtual QT64 pattern (64 rows over 104 deg, 0.3 deg azimuth, 60 m); virtual submap = 5 virtual scans on 1 m | map keyframes every 2 m of the drive | bench 11.1 |
| Map builder | merge 0.6 m, seen in at least 2 views | car map builder | bench |
| Earlier views of the query | 1 s submaps every 0.5 m of walk odometry; the one nearest to 10, 20, ..., 60 m of path | scans at the first frame past each 10 m | bench 16 |
| Accumulated map views | virtual walk on the grid (section 3.2; new, not tuned) | earlier map keyframes | this document |

Engine, list of 50, count radius 0.3 m, 5 candidates, exclusion 30 m, other place 5 m, tail above the 90 % value,
eps 1e-3, window 10 m / 60 m / 64 corners / 2,000 landmarks: car values.

## 5. Results (tuning and validation)

### 5.1 Ours per site

Entries: queries / TP / FP / wrong place / no answer; control answers over both other development site maps (two per
query); R100.

| Row | Split | Christ Church | Keble College | Observatory Quarter | total | control answers | R100 % |
|---|---|---|---|---|---|---|---|
| ours_uf, 1 s submap | tuning | 441 / 62 / 0 / 0 / 379 | 661 / 594 / 0 / 0 / 67 | 192 / 153 / 1 / 0 / 38 | 1,294 / **809** / 1 / 0 / 484 | 0 of 2,588 | 59.3 |
| ours_uf, 1 s submap | validation | 397 / 93 / 0 / 0 / 304 | 342 / 312 / 0 / 0 / 30 | 189 / 146 / 0 / 0 / 43 | 928 / **551** / 0 / 0 / 377 | 0 of 1,856 | 64.0 |
| ours_ufa, earlier views | tuning | 441 / 23 / 0 / 0 / 418 | 661 / 650 / 1 / 0 / 10 | 192 / 189 / 1 / 0 / 2 | 1,294 / **862** / 2 / 0 / 430 | **1** of 2,588 | 49.7 |
| ours_ufa, earlier views | validation | 397 / 79 / 0 / 0 / 318 | 342 / 338 / 0 / 0 / 4 | 189 / 187 / 0 / 0 / 2 | 928 / **604** / 0 / 0 / 324 | 0 of 1,856 | 68.5 |
| ours_uf, single raw scan | tuning | 441 / 17 / 0 / 0 / 424 | 661 / 362 / 1 / 0 / 298 | 192 / 107 / 2 / 0 / 83 | 1,294 / 486 / 3 / 0 / 805 | 0 of 2,588 | 23.9 |
| ours_uf, single raw scan | validation | 397 / 34 / 0 / 0 / 363 | 342 / 191 / 0 / 0 / 151 | 189 / 118 / 0 / 0 / 71 | 928 / 343 / 0 / 0 / 585 | 0 of 1,856 | 46.9 |

- No wrong place in any row. Every FP is a near answer: 2.1-3.2 m, or 0.3 m at 6.3 deg (one raw scan).
- The one control answer: Christ Church 03 / 3d57c2bb19329f53 (indoor, 7 views) on the Observatory Quarter map,
  accumulated, S 4.52, G 5.39, Fc 3.02. It comes from the light accumulated views of that map (section 3.2).
- Against the control map of the stored rows only (one control per query, as the baselines): 0 control answers in
  every row.
- Earlier views help where the single view finds the place (Keble College 594 -> 650, Observatory Quarter 153 ->
  189 on tuning) and hurt at Christ Church (62 -> 23), whose accumulated level of s is 117.

### 5.2 Decision variants on the same runs (totals: TP / FP / wrong / control answers)

| Row | S, G only | S, G, F >= 3.7 | S, G, Fc >= 3 (final) |
|---|---|---|---|
| ours_uf, submap, tuning / validation | 812 / 1 / 0 / 0; 560 / 0 / 0 / 0 | 808 / 1 / 0 / 0; 550 / 0 / 0 / 0 | 809 / 1 / 0 / 0; 551 / 0 / 0 / 0 |
| ours_ufa, tuning / validation | 867 / 2 / 0 / 1; 608 / 0 / 0 / 1 | 863 / 2 / 0 / 1; 605 / 0 / 0 / 1 | 862 / 2 / 0 / 1; 604 / 0 / 0 / 0 |
| ours_uf, raw scan, tuning / validation | 565 / 4 / 1 / 9; 399 / 0 / 0 / 4 | 472 / 3 / 0 / 1; 333 / 0 / 0 / 0 | 486 / 3 / 0 / 0; 343 / 0 / 0 / 0 |

On single raw scans the third test removes the 1 wrong place and 13 control answers of the two tests.

### 5.3 Baselines (stored rows, scored the same way; no rerun)

Totals: queries / TP / FP / wrong place / no answer; control answers (one control map per query); R100. The
baselines keep their frozen thresholds (docs/spires_baselines.md 3.0). Fine-tuned rows: tuning = the 390 held-out
queries only.

| Method | cloud | tuning | control | R100 % | validation | control | R100 % |
|---|---|---|---|---|---|---|---|
| **ours_uf** | submap | 1,294 / 809 / 1 / 0 / 484 | 0 of 2,588 | 59.3 | 928 / 551 / 0 / 0 / 377 | 0 of 1,856 | 64.0 |
| **ours_ufa** | submap, earlier views | 1,294 / 862 / 2 / 0 / 430 | 1 of 2,588 | 49.7 | 928 / 604 / 0 / 0 / 324 | 0 of 1,856 | 68.5 |
| BEVPlace++ fine-tuned | submap | 390 / 257 / 11 / 0 / 122 | 0 of 390 | 9.7 | 928 / 601 / 41 / 5 / 286 | 1 of 928 | 1.4 |
| KISS-Matcher | submap | 1,294 / 501 / 2 / 0 / 791 | 0 of 1,294 | 26.2 | 928 / 295 / 3 / 0 / 630 | 0 of 928 | 8.6 |
| EgoNN fine-tuned | submap | 390 / 63 / 2 / 0 / 325 | 0 of 390 | 1.3 | 928 / 164 / 3 / 0 / 761 | 0 of 928 | 1.7 |
| BTC | submap | 1,294 / 189 / 2 / 0 / 1,103 | 0 of 1,294 | 13.8 | 928 / 141 / 4 / 1 / 783 | 0 of 928 | 12.0 |
| STD | submap | 1,294 / 66 / 0 / 0 / 1,228 | 0 of 1,294 | 5.1 | 928 / 33 / 1 / 1 / 894 | 0 of 928 | 0.1 |
| Scan Context | submap | 1,294 / 8 / 33 / 0 / 1,253 | 0 of 1,294 | 0.0 | 928 / 10 / 21 / 0 / 897 | 0 of 928 | 0.1 |
| KISS-Matcher, accumulated 20 m | submap | 1,294 / 186 / 0 / 0 / 1,108 | 0 of 1,294 | 14.4 | 928 / 161 / 0 / 0 / 767 | 0 of 928 | 24.4 |
| BEVPlace++ (public), accumulated 10 m | submap | 1,294 / 19 / 2 / 0 / 1,273 | 0 of 1,294 | 0.5 | 928 / 26 / 2 / 0 / 900 | 0 of 928 | 1.2 |
| Scan Context, accumulated 60 m | submap | 1,294 / 0 / 0 / 0 / 1,294 | 0 of 1,294 | 0.0 | 928 / 1 / 12 / 10 / 915 | 0 of 928 | 0.0 |
| **ours_uf** | raw scan | 1,294 / 486 / 3 / 0 / 805 | 0 of 2,588 | 23.9 | 928 / 343 / 0 / 0 / 585 | 0 of 1,856 | 46.9 |
| BEVPlace++ fine-tuned | raw scan | 390 / 249 / 9 / 0 / 132 | 0 of 390 | 18.7 | 928 / 557 / 48 / 16 / 323 | 3 of 928 | 7.5 |
| KISS-Matcher | raw scan | 1,294 / 196 / 0 / 0 / 1,098 | 0 of 1,294 | 15.1 | 928 / 114 / 3 / 0 / 811 | 0 of 928 | 0.9 |
| EgoNN fine-tuned | raw scan | 390 / 157 / 11 / 0 / 222 | 0 of 390 | 3.6 | 928 / 324 / 29 / 4 / 575 | 3 of 928 | 1.6 |
| BTC | raw scan | 1,294 / 8 / 5 / 0 / 1,281 | 0 of 1,294 | 0.2 | 928 / 16 / 7 / 4 / 905 | 1 of 928 | 1.7 |
| STD | raw scan | 1,294 / 4 / 0 / 0 / 1,290 | 0 of 1,294 | 0.3 | 928 / 2 / 0 / 0 / 926 | 0 of 928 | 2.7 |
| Scan Context | raw scan | 1,294 / 3 / 18 / 0 / 1,273 | 0 of 1,294 | 0.0 | 928 / 3 / 11 / 0 / 914 | 0 of 928 | 0.1 |

- Validation: BEVPlace++ fine-tuned has more TP than ours_uf (601 against 551) at 46 FP (5 wrong places) and 1
  control answer; ours_ufa has 604 TP at 0 FP. R100: ours 64.0 / 68.5, every baseline at most 24.4.
- Missing: the fine-tuned rows have no tuning numbers on all 1,294 tuning queries (390 held out only); no baseline has
  an accumulated single-scan row; EgoNN fine-tuned and BEVPlace++ fine-tuned have no accumulated row.

## 6. Diagnosis (tuning and validation; ORACLE: reads the ground truth)

Per own query: the class (below), the share of its landmarks found again at the true pose (a map landmark of the same
type within 0.3 m = the count radius, and within 1 m), the true place (a hypothesis within 2 m of the truth) in the
first 5 and in the list of 50, the tilt error (angle between the IMU gravity of the levelling and the vertical of
the ground truth), and the distance of the lead's competitor from the pick.

### 6.1 Classes of the own queries (ours_uf, 1 s submap; tuning + validation)

| Class | tuning (indoor / outdoor) | validation (indoor / outdoor) | Christ Church share |
|---|---|---|---|
| TP | 809 (15 / 794) | 551 (77 / 474) | 155 of 1,360 |
| FP, near | 1 (0 / 1) | 0 | 0 |
| no answer: true place not in the list of 50 | 259 (226 / 33) | 111 (84 / 27) | 262 of 370 |
| no answer: true place in the list, another place picked | 26 (13 / 13) | 22 (14 / 8) | 27 of 48 |
| no answer: right pick, S fails | 155 (64 / 91) | 199 (129 / 70) | 314 of 354 |
| no answer: right pick, S passes, G fails | 41 (1 / 40) | 36 (1 / 35) | 69 of 77 |
| no answer: right pick, S and G pass, Fc fails | 3 (2 / 1) | 9 (4 / 5) | 11 of 12 |

Earlier views (ours_ufa, tuning + validation): not in the list 161 + 50 (208 indoor); right pick, S fails 255 + 238
(Christ Church 486 of 493); G fails 5 + 30; Fc fails 5 + 4; another place picked 4 + 2.

Which test refuses (own queries with a pick and no answer, ours_uf): tuning 484 (S fails 439, G 460, Fc 421; only S
4, only G 30, only Fc 3); validation 377 (S 332, G 310, Fc 278; only S 34, only G 27, only Fc 9). Most refused
queries fail S and G together; Fc alone refuses 12 of 861.

Quantities per class (ours_uf; tuning / validation):

| Class | objects (median) | corners (median) | found again 0.3 m, objects / corners | found again 1 m, objects / corners | tilt error deg (median / p95) |
|---|---|---|---|---|---|
| TP | 55 / 61 | 148 / 154 | 0.17 / 0.29; 0.17 / 0.29 | 0.67 / 0.78; 0.66 / 0.77 | 1.49 / 3.48; 1.65 / 3.81 |
| right pick, S fails | 28 / 33 | 88 / 82 | 0.11 / 0.25; 0.12 / 0.27 | 0.54 / 0.69; 0.58 / 0.75 | 1.41 / 3.70; 1.81 / 4.27 |
| right pick, G fails | 35 / 32 | 91 / 80 | 0.11 / 0.33; 0.13 / 0.43 | 0.56 / 0.79; 0.57 / 0.86 | 1.37 / 3.16; 1.19 / 2.50 |
| another place picked | 28 / 34 | 88 / 92 | 0.09 / 0.15; 0.09 / 0.13 | 0.46 / 0.58; 0.59 / 0.59 | 2.08 / 5.54; 2.28 / 5.73 |
| not in the list of 50 | 34 / 38 | 104 / 96 | 0.04 / 0.05; 0.05 / 0.07 | 0.21 / 0.27; 0.31 / 0.33 | 1.91 / 5.14; 1.77 / 4.16 |

Found again at 0.3 m (mean of both types) against the result (ours_uf, tuning; validation in brackets):

| Found again | queries | TP % | true place in the list of 50 % |
|---|---|---|---|
| below 0.05 | 159 (45) | 0 (0) | 2 (4) |
| 0.05-0.1 | 95 (60) | 6 (7) | 22 (37) |
| 0.1-0.2 | 365 (322) | 61 (56) | 92 (91) |
| 0.2-0.3 | 572 (404) | 86 (74) | 100 (100) |
| 0.3 and more | 103 (97) | 87 (71) | 100 (100) |

Indoor against outdoor (ours_uf): found again at 0.3 m, objects / corners: indoor 0.05 / 0.05 (tuning), 0.11 / 0.19
(validation); outdoor 0.16 / 0.29 and 0.16 / 0.29. True place in the list of 50: indoor 30 % / 73 %, outdoor 97 % /
96 %. TP: indoor 5 % / 25 %, outdoor 82 % / 77 %.

Lead refusals (ours_uf): the competitor is more than 30 m from the pick in 40 of 41 (tuning) and 32 of 36
(validation); median 68 m and 65 m. These are look-alike places, mostly in the symmetric quadrangles of Christ Church.

### 6.2 Map statistics against the real negatives

Real negatives of a map: control queries on it and own queries whose pick is more than 15 m from the truth (1 s
submaps, tuning + validation). If the views represent the negatives, 10 % of the negatives lie above the views' 90 %
value.

| Map | views: b at 50 / 90 / 99 % / max | negatives: s at 50 / 90 / 99 % / max | share above the views' 90 % value | share with S >= 2 (nominal 0.01) | share with S >= 3 (nominal 0.001) | largest min(S, G, Fc) of a negative |
|---|---|---|---|---|---|---|
| Christ Church, single | 7.5 / 22.9 / 31.2 / 34.5 | 8.2 / 11.5 / 15.3 / 34.5 | 0.006 | 0.0012 | 0 | 0.95 |
| Keble College, single | 7.6 / 11.5 / 13.8 / 15.8 | 8.4 / 12.1 / 15.2 / 16.4 | 0.139 | 0.0275 | 0 | 2.30 |
| Observatory Quarter, single | 5.1 / 7.1 / 10.7 / 12.4 | 6.8 / 9.8 / 12.6 / 16.8 | 0.417 | 0.0470 | 0.0016 | 2.63 |
| Christ Church, accumulated | 28.5 / 61.2 / 82.4 / 88.8 | 13.8 / 20.0 / 25.9 / 92.4 | 0.001 | 0.0006 | 0 | 0.57 |
| Keble College, accumulated | 15.0 / 26.1 / 31.0 / 35.6 | 16.1 / 25.0 / 31.2 / 36.0 | 0.072 | 0.0066 | 0 | 1.22 |
| Observatory Quarter, accumulated | 6.0 / 9.4 / 13.4 / 15.5 | 11.4 / 17.2 / 22.6 / 36.5 | 0.709 | 0.1948 | 0.0130 | 3.02 |

- Christ Church: the views (copies of the TLS landmarks, no sensor noise) reach high counts at the symmetric
  look-alike places of the quadrangles; the real queries do not. The levels are 2-6 times too strict there. This
  refuses most right picks at Christ Church (314 of 354 "S fails").
- Keble College: the views fit the negatives (13.9 % against 10 %).
- Observatory Quarter: the views are too light (41.7 % single, 70.9 % accumulated). With earlier views, 1.3 % of
  its negatives reach S >= 3 (13 times eps); the one control answer of section 5.1 is on this map. Third test and
  lead keep the other negatives out (largest min(S, G, Fc) 3.02, the control answer itself).

### 6.3 The five largest causes (ours_uf, 1 s submap, tuning + validation; 861 queries without an answer, 1 FP)

1. **The true place is not in the list of 50: 370 queries (310 indoor; 262 at Christ Church).** Their landmarks are
   not found again in the TLS map: 0.04-0.05 at 0.3 m and 0.21-0.33 at 1 m (TP: 0.17 / 0.29 and 0.67 / 0.78). Below
   0.05 found again, no query is a TP.
2. **Right pick, the count test S fails: 354 queries (314 at Christ Church; 193 indoor).** The map statistics of
   Christ Church are too strict (section 6.2: the TLS views reach counts that real queries do not). Second part:
   fewer and less repeatable landmarks (objects 28-33 against 55-61 for TP; found again at 0.3 m 0.11-0.12 against
   0.17).
3. **Right pick, the lead test G fails: 77 queries (69 at Christ Church; 75 outdoor).** The competitor is a look-alike
   place more than 30 m away in 72 of 77 (symmetric quadrangles).
4. **Another place picked although the true place is in the list: 48 queries.** Low found-again share (0.09 / 0.13-0.15
   at 0.3 m) and the largest tilt errors (p95 5.5-5.7 deg).
5. **Third test Fc fails at the right pick: 12 queries** (11 at Christ Church; objects found again at 0.3 m 0.09). The
   one FP is a near answer (Observatory Quarter 01, 3.2 m).

With earlier views, cause 2 grows (493: Christ Church accumulated level of s 117) and cause 1 shrinks (211).

### 6.4 What a better front-end for hand-held data against a TLS map must deliver (ranked)

1. **Landmarks that are found again against the TLS indoors.** Indoor found again at 0.3 m 0.05-0.11 (objects) and
   0.05-0.19 (corners) against 0.16 / 0.29 outdoors; the true place is in the list for 30-73 % of the indoor queries
   against 96-97 % outdoors; 310 of the 370 queries of cause 1 are indoor. TP rate indoor 5-25 %, outdoor 77-82 %.
2. **Higher repeatability at the count radius (0.3 m), between the two sensors.** Of the TP landmarks 67-78 % are
   found again within 1 m but only 17-29 % within 0.3 m: most correspondences lie at 0.3-1 m. The answer rate rises
   from 0 % (below 0.05) to 86 % (0.2-0.3) with the found-again share. The right picks refused by S have 0.11-0.12
   (objects).
3. **The same response on the TLS views as on the hand-held queries.** The map statistics come from views made of
   TLS landmarks; at Christ Church they are 2-6 times stricter than the real negatives, at Observatory Quarter too
   loose (section 6.2). A front-end whose TLS landmarks look like hand-held landmarks (or a view model with the
   query's noise and drop-out) would make the statistics fit; this alone holds most of the 354 queries of cause 2.
4. **Landmarks that separate symmetric places.** 72 of 77 lead refusals have their competitor more than 30 m away
   (the mirrored quadrangles of Christ Church); views there reach counts of 34.5 at wrong places.
5. **More objects per query.** Refused right picks have 28-35 objects (median), TP 55-61; the third test fails on
   queries with few objects found again.
6. **No dependence on the IMU levelling.** The tilt error is 1.5-1.7 deg (median) and 3.5-3.8 deg (p95) for TP and up
   to 5.1-5.7 deg (p95) for the misses of causes 1 and 4. A landmark set that does not need the vertical, or a
   levelling from the scene (ground or walls), removes this error. Evidence weaker than for items 1-4.

## 7. Bodleian Library 02 (opened site; scored once with the final design; nothing chosen on it)

Controls: the Bodleian queries on the three development maps (999) and the development tuning queries on the
Bodleian map (1,294). No single-scan row (no single-scan landmarks and no virtual-scan map at Bodleian).

| Method | cloud | queries / TP / FP / wrong place / no answer | control answers | R100 % |
|---|---|---|---|---|
| **ours_uf** | submap | 333 / 154 / 0 / 0 / 179 (indoor 4 of 42, outdoor 150 of 291) | 0 of 2,293 | 62.8 |
| **ours_ufa** | submap, earlier views | 333 / 159 / 1 / 0 / 173 (indoor 12, outdoor 147) | 0 of 2,293 | 45.3 |
| BEVPlace++ fine-tuned | submap | 333 / 260 / 7 / 0 / 66 | 1 of 2,293 | 42.0 |
| BTC | submap | 333 / 130 / 8 / 3 / 195 | 3 of 2,293 | 9.3 |
| EgoNN fine-tuned | submap | 333 / 41 / 5 / 1 / 287 | 0 of 2,293 | 1.5 |
| STD | submap | 333 / 15 / 8 / 3 / 310 | 0 of 2,293 | 0.0 |
| KISS-Matcher | submap | 333 / 3 / 0 / 0 / 330 | 0 of 2,293 | 7.5 |
| Scan Context | submap | 333 / 1 / 0 / 0 / 332 | 0 of 2,293 | 0.6 |
| BEVPlace++ fine-tuned | raw scan | 333 / 228 / 13 / 0 / 92 | 6 of 2,293 | 39.9 |
| EgoNN fine-tuned | raw scan | 333 / 85 / 14 / 1 / 234 | 13 of 2,293 | 2.1 |
| BTC | raw scan | 333 / 3 / 17 / 12 / 313 | 5 of 2,293 | 0.6 |
| STD | raw scan | 333 / 5 / 3 / 0 / 325 | 0 of 2,293 | 0.3 |
| KISS-Matcher | raw scan | 333 / 4 / 0 / 0 / 329 | 0 of 2,293 | 4.2 |
| Scan Context | raw scan | 333 / 0 / 0 / 0 / 333 | 0 of 2,293 | 0.9 |

Bodleian map levels: single view s 32.9, g 14.6, F 4.50; accumulated s 103.0, g 31.2, F 4.05 (538 views). The stored
fixed-threshold row 11 C found 243 of 333 (docs/spires_tls_bench.md 23.3); the map-based levels are stricter here, as
at Christ Church. No accumulated baseline row exists for Bodleian.

## 8. Run time per query (workstation, RTX 5090, exclusive GPU lock; 150 tuning queries)

Median / 95th percentile, ms. Reading the scans from the NAS is not counted.

| Stage | median | p95 |
|---|---|---|
| 1 s submap: GICP over the window (10 steps) and join | 231.8 | 359.6 |
| of it: one GICP step | 21.7 | 33.0 |
| Objects, bench detector (processor) | 255.6 | 555.5 |
| Top-view corners, bench detector (processor) | 110.5 | 159.3 |
| Objects and top-view corners on the GPU front-end of the cars (`frontend_cuda`, same values) | 3.7 | 5.2 |
| Engine, count check and decision | 3.8 | 4.7 |
| **Full chain, bench detectors (submap + detectors + engine)** | **623.7** | **972.6** |
| **Full chain, GPU front-end (submap + GPU front-end + engine)** | **239.9** | **367.3** |
| Online form: one GICP step per scan + GPU front-end + engine | 29.2 | 47.1 |

- The GPU front-end gives the same number of objects and corners as the bench detectors on 150 of 150 queries; its
  landmark positions were not compared and its answers were not run.
- The submap build dominates when it is redone per query; with the odometry running per scan (one GICP step), the
  query costs about 29 ms.
- Engine time in the query runs (shared lock, not clean): 2.5-3.6 ms single view, 5.4-7.0 ms with earlier views.

## 9. Not done

- The calibrated test is offline; the engine branch `feat/f-calibrated` did not exist on the base commit.
- No baseline rerun; no single-scan row at Bodleian; no accumulated baseline at Bodleian.
- The virtual walk of section 3.2 is a design decision; it is not tuned and it misfits Observatory Quarter.
