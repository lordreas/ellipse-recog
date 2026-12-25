# Our final LiDAR design on the protocol of Outram (2026-12-23)

**Question.** How does the frozen final design (single scan `ours_uf`, accumulated query `ours_ufa`;
[map_null.md](map_null.md) sections 13 and 15) score on the evaluation protocol of Outram (Yin et al., ICRA 2024),
so that our numbers stand beside Outram's published Table II? Outram itself does not run on our data
([baselines_extra.md](baselines_extra.md) section 3); the comparison is with its published numbers. Nothing of our
method was changed or tuned.

**Answer.** Single scan, every query answered (no refusal), success at 5 m / 10 deg: DCC01 61.3 %, DCC02 97.3 %,
KAIST01 97.4 %, KAIST03 99.96 % (Outram 82.53 / 90.48 / 84.41 / 85.64 %). On DCC01 the stored ground truth of DCC01
is offset from that of the map drive DCC03 by 4.5 m (median; 90 % value 6.6 m): in a 500-query sample, 189 of the
190 failures at 5 m are offsets of the truth, and against the truth corrected by GICP registration the success rate
is 99.8 %. With our decision: 94-99.9 % of the queries answered, no answer beyond 15 m on any of the four drives.

**Code.** `scripts/outram_protocol/` (`run.py`: map, queries, map-only statistics; `truth.py`: registration sample;
`evaluate.py`: tables; `chain.sh`: all runs in order). Outputs: `/media/leonard/T9/ellipse-recog/outram_protocol/`
(`runs/`, `maps/`, `map_null/`, `truth/samples.parquet`, `eval.json`; `mulran/`: copies of the 12,663 scans (13 GB) read
here, made in parallel because serial reads from the NAS took 0.4-2.5 s each; the reader falls back to the NAS). No change in `src/` or in existing scripts:
the runners of `scripts/lidar_benchmarks/` (`lc.unified`, `lc.Accum`, `map_null.run_views`, `map_null.file_rule`,
`tail_model`, `tail_p`) and `scripts/paper_tables/truth_check.one` are called as they are.

## 1. Protocol as read in the paper

Source: `literature/pdf/yin2024outram.pdf`, section IV "Experimental results", page 5 (setup, Table I, metric) and
page 6 (Tables II and III, runtime, storage).

- **Maps and queries** (Table I, p. 5): map MulRan DCC03 (5.7 km, 7,479 scans), queries DCC01 (5,542 scans, 20 days
  apart) and DCC02 (7,561, 1 month); map KAIST02 (6.3 km, 8,941 scans), queries KAIST01 (8,226, 2 months) and
  KAIST03 (8,629, 10 days); MCD NTU 01 map, NTU 02 / 13 queries. The scan counts equal the number of files in the
  `Ouster/` folders, so every scan is a query. No sub-sampling and no removal of stationary scans is mentioned.
- **Map** (p. 5): registration-based methods: the semantically labelled scans (pole, trunk, car) of the map drive
  joined with the ground-truth poses; retrieval methods: every map scan in the database.
- **Task**: one query scan, no prior; every query gets a pose (Table II gives no answer rate and no refusal).
- **Metric** (p. 5): e_trans = norm of the translation of T_est T_gt^-1, e_rot = arccos((trace - 1) / 2); success
  ("valid") = e_trans < 5 m and e_rot < 10 deg. Success rate per query drive; ATE and ARE = mean errors over the
  successful queries only (one value per method in Table II).
- **Time and storage** (p. 6): mean time per query on an Intel i9-13900 with 32 GB, all methods in C++ (Outram
  306.8 ms; 190 ms of it the maximum clique); storage on KAIST02 (8,941 frames): Outram 513 kB, GOSMatch 4.8 MB,
  STD 62.4 MB.

## 2. What differs in our run

- **Scans.** Our MulRan reader ([lidar_benchmarks.md](lidar_benchmarks.md) B.1) drops scans of another size than
  1 MB and scans more than 50 ms outside the pose stamps (no ground truth): queries DCC01 5,407, DCC02 7,477,
  KAIST01 8,138, KAIST03 8,563 (135 / 84 / 88 / 66 fewer than the paper). Rates are given over our queries; rates
  over the paper's scan counts (dropped scans counted as failures) are in `eval.json` (single scan 59.8 / 96.2 /
  96.3 / 99.2 %).
- **Map.** Our usual map: 2 m keyframes of the map drive with their ground-truth poses (DCC03 2,261 keyframes,
  KAIST02 2,509), map builder and engine of the final design, unchanged. No semantic labels.
- **Forced answer.** The method's pose (the hypothesis picked by the count check among the first five); the
  decision is not applied. In every query the method returned a pose.
- **Our decision** (second reading, not in Outram's protocol): the frozen map rule (S, G >= 3 against the map-only
  statistics of the same map; single scan: every map view, at least 20 views; accumulation: accumulated map views
  built like a real query, window exclusion, at least 100 views). The map-only statistics were computed here for the
  two new maps (map only, no query).
- **Accumulated query** (`ours_ufa`) uses more than one scan: the query scan plus earlier scans of the same drive at
  every 10 m back to 60 m, moved by scan-to-scan GICP odometry (no ground truth). Not Outram's task; marked.
- **Ground truth.** The stored truth of every table (global_pose.csv with the base-to-Ouster transform). Because the
  truths of two MulRan sessions are offset locally ([mulran_truth_check.md](mulran_truth_check.md)), the success
  rates are also given against a corrected truth for 500 queries per pair (section 4).
- **Time.** Full chain as in our tables: landmark extraction of the query scan (empty landmark cache) + engine +
  decision, 400 evenly spread queries per pair, exclusive GPU lock, AMD Ryzen 7 9800X3D with an RTX 5090. Outram's
  times come from another machine and run on the processor.

## 3. Results against the stored truth

Success = below 5 m and 10 deg (Outram); found = within 2 m and 5 deg (ours); wrong = beyond 15 m. Rates in % of the
queries of the drive. ATE / ARE: mean errors of the successes; for the published rows one value per method, for ours
per drive and pooled over the four drives.

| Method | DCC01 | DCC02 | KAIST01 | KAIST03 | ATE (m) | ARE (deg) | Time (ms) |
|---|---|---|---|---|---|---|---|
| STD (published) | 17.57 | 18.06 | 49.61 | 38.96 | 0.23 | 0.54 | 7.18 |
| GOSMatch (published) | 48.61 | 50.17 | 35.93 | 51.98 | 1.92 | 2.06 | 12.08 |
| Ankenbauer et al., constrained (published) | 0.072 | 0.032 | 0.025 | 0.012 | 2.81 | 3.17 | 345.3 |
| Outram, pure geometry (published) | 50.65 | 66.93 | 41.90 | 42.17 | 0.69 | 2.70 | 323.8 |
| Outram (published) | 82.53 | 90.48 | 84.41 | 85.64 | 0.40 | 1.83 | 306.8 |
| **Ours, single scan, forced answer** | 61.25 | 97.30 | 97.36 | 99.96 | 1.03 | 0.84 | 10.6-20.5 |
| Ours, accumulated query (more than one scan), forced answer | 58.59 | 99.32 | 99.99 | 100.00 | 1.15 | 1.26 | 18.8-20.9 |

Ours per drive (DCC01 / DCC02 / KAIST01 / KAIST03):

| Reading | Single scan (`ours_uf`) | Accumulated query (`ours_ufa`) |
|---|---|---|
| Forced: ATE (m) | 3.15 / 1.37 / 0.64 / 0.30 | 3.20 / 1.49 / 0.73 / 0.49 |
| Forced: ARE (deg) | 0.69 / 0.61 / 0.91 / 1.03 | 1.15 / 1.20 / 1.19 / 1.44 |
| Forced: median translation error (m) | 4.51 / 1.18 / 0.62 / 0.14 | 4.70 / 1.15 / 0.64 / 0.39 |
| Forced: found (2 m, 5 deg) % | 16.1 / 78.7 / 96.3 / 98.8 | 15.6 / 76.6 / 99.3 / 98.8 |
| Forced: wrong (> 15 m), queries | 0 / 202 / 215 / 3 | 0 / 11 / 1 / 0 |
| Decision: answered % | 97.2 / 94.3 / 96.1 / 99.9 | 99.4 / 96.5 / 97.9 / 99.96 |
| Decision: success % of the answers | 62.5 / 100.0 / 100.0 / 100.0 | 58.5 / 99.96 / 100.0 / 100.0 |
| Decision: success % of the queries | 60.8 / 94.3 / 96.1 / 99.9 | 58.1 / 96.5 / 97.9 / 99.96 |
| Decision: wrong (> 15 m) | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Decision: found / near / wrong | 868 / 4,388 / 0; 5,665 / 1,388 / 0; 7,741 / 81 / 0; 8,452 / 103 / 0 | 818 / 4,556 / 0; 5,531 / 1,686 / 0; 7,911 / 57 / 0; 8,460 / 100 / 0 |

- DCC02, KAIST01, KAIST03: the single scan succeeds on 97.3-99.96 % of the queries against Outram's 84.41-90.48 %.
  The forced answer has 202 and 215 answers beyond 15 m on DCC02 and KAIST01; the decision refuses all of them
  (and 3-6 % of the queries).
- DCC01: 61.25 % against Outram's 82.53 %. Our answers sit at a median 4.5 m from the stored truth, almost never
  turned (ARE 0.7 deg); this is the offset of the two sessions' truths (section 4), not a wrong place: 0 answers
  beyond 15 m.
- Mean errors: our ATE 1.03 m (single scan, pooled) is above Outram's 0.40 m against the stored truth, again mostly
  the truth offset (DCC01 3.15 m, DCC02 1.37 m); against the corrected truth it is 0.10-0.16 m (section 4).

## 4. Against the truth corrected by registration (500 queries per pair, fixed seed)

Sample: 500 query scans per pair drawn at random (seed 20261223) from all queries. For each, GICP of the query scan
against the map scan nearest to our single-scan answer (`truth_check.one`, the method of
[mulran_truth_check.md](mulran_truth_check.md): coarse to fine, start (a) from the stored truth, start (b) from our
answer; counted when both end within 0.5 m and 1 deg). Queries whose single-scan answer lies beyond 15 m of the
truth: registered from the truth only and kept with the stored truth (an offset of a few metres cannot turn them
into successes). The corrected truth is a property of the query; it is applied to both rows.

| Pair | Counted (of 500) | Answers beyond 15 m | Offset truth to registration, median / 90 % (m) | Single scan: success stored -> corrected % | Failures at 5 m: of them truth offsets | ATE / ARE corrected (m / deg) | Accumulated: success stored -> corrected % |
|---|---|---|---|---|---|---|---|
| DCC01 -> DCC03 | 499 | 0 | 4.45 / 6.57 | 62.0 -> 99.8 | 190: 189 | 0.15 / 0.46 | 58.6 -> 99.8 |
| DCC02 -> DCC03 | 481 | 19 | 1.15 / 2.80 | 96.2 -> 96.2 | 19: 0 | 0.16 / 0.50 | 99.6 -> 98.8 |
| KAIST01 -> KAIST02 | 486 | 14 | 0.51 / 1.21 | 97.2 -> 97.2 | 14: 0 | 0.14 / 0.57 | 100.0 -> 100.0 |
| KAIST03 -> KAIST02 | 499 | 1 | 0.12 / 0.73 | 99.8 -> 99.8 | 1: 0 | 0.10 / 0.39 | 100.0 -> 100.0 |

- DCC01: 189 of the 190 failures at 5 m are offsets of the truth; the one left (frame 2,998) has no counted
  registration (the two starts disagree). Found (2 m, 5 deg) on the sample: 82 -> 499.
- DCC02, KAIST01, KAIST03: every failure at 5 m of the sample is an answer beyond 15 m (a wrong place), none is an
  offset; the offsets lie below 5 m there (median 0.1-1.2 m).
- With the decision on the sample: no answer beyond 15 m; the answers are found against the corrected truth in all
  sampled answers (single scan 490 / 471 / 480 / 498 answered and found).
- Accumulation on DCC02: 4 sampled answers (frames 377-467, at the start of the drive) move from 4.6-5.0 m to
  5.2-5.6 m against the corrected truth: errors of the accumulated query there (odometry), not of the truth.

## 5. Time and map size

Time per query (ms; full chain; 400 evenly spread queries per pair; exclusive GPU lock). The main table gives the
range of the means over the four pairs (Outram reports the mean). Front-end = landmark extraction of the query scan;
for the accumulated query the extraction of the query scan is inside the whole call (earlier scans read from the
landmark cache, as on the robot) and is not reported apart.

| Pair | Single scan: mean / median / 90 % | Single scan: front-end / engine and decision (median) | Accumulated: mean / median / 90 % | Accumulated: engine and decision (median) |
|---|---|---|---|---|
| DCC01 -> DCC03 | 20.5 / 16.8 / 31.6 | 9.7 / 6.0 | 20.0 / 19.5 / 23.5 | 12.1 |
| DCC02 -> DCC03 | 11.0 / 10.5 / 12.7 | 5.3 / 4.7 | 19.2 / 18.4 / 22.5 | 11.3 |
| KAIST01 -> KAIST02 | 10.8 / 10.6 / 12.2 | 5.3 / 4.8 | 20.9 / 20.1 / 24.5 | 11.7 |
| KAIST03 -> KAIST02 | 10.6 / 10.3 / 12.1 | 5.2 / 4.6 | 18.8 / 17.9 / 22.4 | 10.7 |

Outram: 306.8 ms mean (processor), STD 7.18 ms, GOSMatch 12.08 ms (published, other machine).

Map on disk:

| Map | Length | Keyframes | Landmark map | Engine cache | Layout of the finer index | Statistics of the decision |
|---|---|---|---|---|---|---|
| DCC03 | 5.42 km | 2,261 | 15.2 MB | 362.2 MB | 102.9 MB | 24 bytes |
| KAIST02 | 5.97 km | 2,509 | 13.3 MB | 304.4 MB | 89.8 MB | 24 bytes |

The robot needs the landmark map and the 24 bytes; the engine cache and the layout are built from it at the load
(as [map_null.md](map_null.md) 13.1). The map folder also holds `index.npz` (170 / 142 MB) of the older engine, not
read by the final design. Outram's map of KAIST02: 513 kB (semantic clusters); ours is 26 times larger as landmark
map and about 800 times larger as loaded.

## 6. Limits of the comparison

- Published numbers from another machine (Intel i9-13900, processor only) against our runs on a GPU; times are not
  of the same hardware.
- KAIST01-03 are test sequences of our MulRan loop-closure set (docs/lidar_benchmarks.md B); this run uses KAIST01
  and KAIST03 as queries again. Our MulRan development data are Riverside03 and Riverside01 -> 03 only (corrected
  2026-12-25, docs/proof/numbers.md D9; was: "KAIST01-03 are development sequences of ours: the engine was not tuned
  on them, but thresholds of baselines were set on them in other studies"). DCC03 is one of our MulRan loop-closure test sequences; here it is used only as a
  map. DCC02 is our across-sessions test drive (there against the map DCC01); DCC01 was a map of ours until now.
- Our usual success limit is 2 m / 5 deg; here 5 m / 10 deg as Outram. With the stored truth the found rate at
  2 m / 5 deg is far lower on DCC01 (16 %) because of the truth offset.
- Outram's success rates are computed against the same stored MulRan truth; its DCC01 numbers carry the same offset
  (Outram's success limit of 5 m lies just above our median offset of 4.5 m on DCC01).
- Our query lists drop 66-135 scans per drive (no full scan or no ground truth); the paper counts all files.
- The accumulated row uses several scans per query; Outram's task is one scan.
- MCD NTU: Outram's third pair (map NTU 01, queries NTU 02 and 13) was not run. The T9 holds `datasets/mcd/`
  ntu_day_01, 02 and 10 (no 13); our front-end values were never set for its LiDAR, and the brief excluded it.
- Not checked: whether the 202 / 215 forced answers beyond 15 m on DCC02 / KAIST01 come from parts of the drives
  outside the map drive's coverage.
