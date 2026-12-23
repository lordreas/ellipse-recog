# One method on all data sets (2026-12-04, development sets only)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Question: does one method U, with changes only at sensor level, work on KITTI, MulRan, NCLT and Oxford Spires? No
test sequence, no Spires validation sequence and no locked site was used.

**Method U**: landmarks = objects + top-view corners in one set; engine `ours_gpu_tri_comb` with `engine.groups` 50;
decision = option `lmrule` test2 (excess count at 0.3 m, pick b, level theta and lead delta). Configs:
`configs/lidar_benchmarks/unified.toml` (KITTI, MulRan: `ours_u_car`; NCLT: `ours_u_nclt`), Spires
`configs/spires/lmrules.toml` `rows.r3_C`. The runs store the test2 score and lead of every query (theta and
margin -1e9 in the run config). Theta and delta are applied after the run. This gives the same answers as a run
with these values. Code: `scripts/lidar_benchmarks/u_runs.sh`, `u_eval.py`, `common_thr.py`; Spires single scans
`scripts/spires/tls_lmrules.py score --variant Cs`.

Development sets: KITTI loop closure 07, 09, 13, 15, 16, 18 and the negatives 03, 04, 10, with controls (13,679
queries, 1,376 control). MulRan loop closure Riverside03 (5,301) and Riverside01 -> 03 (5,301), with control (531).
NCLT 2012-05-26 and 2012-08-20 (11,012; control 1,103 against KITTI 00). Spires tuning (1,294; control 2,588 against
both other tuning sites).

**Two forms in every cell.** (1) The papers' positives: queries with a map entry or an earlier frame within 5 m (3 m
for MulRan loop closure). P = true positives by place (answer within that radius) / by pose (2 m, 5 deg), A =
answers on positives, W = answers on positives outside the radius. (2) All queries: found / near / wrong, and the
control answers. Read the comparison with BEVPlace++ from form (1) first. MulRan Riverside01 -> 03 has only 113
queries within 5 m of a Riverside01 entry in the stored ground truth. Its form (1) is not meaningful (BEVPlace++
and EgoNN also have 0 there). Spires: every tuning query lies in the map, and only P by pose is given.

## 1. Main table (development; data set x variant)

Form (1) "place / pose of positives (W)"; form (2) "found / near / wrong, control".

| Variant | KITTI loop closure | MulRan loop closure Riverside03 | NCLT | Spires tuning |
|---|---|---|---|---|
| Positives | 1,332 | 2,269 | 9,802 | 1,294 |
| Present rule (row of each data set) | 1,179 / 1,179 (0); 1,529 / 0 / 0, 0 | 1,706 / 1,706 (0); 1,932 / 0 / 0, 0 | car values 2,414 / 2,405 (0); scanner values 4,719 / 0 / 0, 0 | 1 s submaps: 953 / 1 / 0, 0 |
| BEVPlace++ at its threshold | 1,287 / 1,287 (0); 1,318 / 0 / 0, 0 | 1,753 / 1,752 (2); 1,868 / 3 / 0, 0 | 7,773 / 7,687 (3); 7,737 / 90 / 0, 0 | - |
| U, Spires pair (18.8, 5) as is | 1,326 / 1,326 (0); 1,777 / 1 / **1,183**, **82** | 2,039 / 2,038 (2); 2,327 / 2 / **108**, 0 | 8,839 / 8,832 (18); 9,193 / 12 / **25**, **8** | 953 (0); 953 / 1 / 0, 0 |
| U, own pair (step 2) | 1,326 / 1,326 (0); 1,646 / 0 / 0, 0 | 1,760 / 1,760 (0); 1,957 / 0 / 0, 0 | 8,061 / 8,056 (4); 8,325 / 9 / 0, 0 | 953 (0); 953 / 1 / 0, 0 |
| U, common pair (82.75, 12) | 1,320 / 1,320 (0); 1,555 / 0 / 0, 0 | 1,760 / 1,760 (0); 1,957 / 0 / 0, 0 | 646 / 646 (0); 646 / 0 / 0, 0 | 134 (0); 134 / 0 / 0, 0 |
| U objects only, Spires pair (ablation) | 1,324 / 1,324 (0); 1,644 / 0 / 0, 0 | 1,904 / 1,904 (0); 2,155 / 0 / 0, 0 | - | - |
| U objects only, own pair (ablation) | 1,327 / 1,327 (0); 1,715 / 3 / 0, 0 | 1,793 / 1,793 (0); 2,011 / 0 / 0, 0 | - | - |
| Ours with accumulation (U + rolling window), own pair | 1,331 / 1,331 (0); 1,859 / 0 / 0, 0 | 1,810 / 1,806 (10); 2,074 / 14 / 0, 0 | 8,974 / 8,773 (1); 9,201 / 216 / 0, 0 | 1 s submaps (above) |
| Spires single scans (item A), own pair (17.9, 3) | - | - | - | 523 (0); 523 / 4 / 0, 0 |

Multi-session MulRan Riverside01 -> 03 (form 2, own pair of the MulRan set): U 432 / 182 / 0; U objects only 96 / 159 / 0;
accumulation 1,556 / 1,039 / 0; present rule 1,296 / 608 / 0 (ratio threshold 3.0); BEVPlace++ 0 / 0 / 0.

## 2. Thresholds per data set (policy of docs/spires_tls_bench.md 19.0: delta from 0, 1, 2, 3, 5, 8, 12 with the most found; theta = largest negative + 2)

| Data set | theta | delta | Share form (theta / n, delta / n) |
|---|---|---|---|
| KITTI | 53.6 | 12 (end of the grid) | 0.19 / 0.1 |
| MulRan (loop closure + multi-session) | 82.75 | 12 (end of the grid) | 0.71 / 0.2 |
| NCLT | 27.75 | 2 | 0.05 / 0.2 |
| Spires tuning | 18.75 | 5 | 0.05 / 0.2 |

The pairs are not close. The negatives of the car data sets (repeated road scenes, many top-view corners per scan:
575 per KITTI scan against 220 on NCLT) reach excess counts of 50-80. On NCLT and Spires they stay below 26.

## 3. One common pair and leave-one-data-set-out

- Common pair = largest theta and largest delta of step 2: (82.75, 12). It gives 0 wrong and 0 control answers on
  all four sets. NCLT falls to 646 and Spires to 134 (table above).
- Leave-one-data-set-out (pair calibrated on the other three, applied to the fourth):

| Applied to | Pair from the other three | Result (form 2) |
|---|---|---|
| KITTI | (82.75, 12) | 1,555 / 0 / 0, 0 |
| MulRan | (53.6, 12) | 3,533 / 874 / **22**, 0 (loop closure and multi-session) |
| NCLT | (82.75, 12) | 646 / 0 / 0, 0 |
| Spires | (82.75, 12) | 134 / 0 / 0, 0 |

  MulRan fails (22 wrong places). The others pass but lose most answers on NCLT and Spires.
- Scale-free form (theta and delta as shares of the query landmarks): the common share pair (0.71, 0.2) accepts
  almost nothing (KITTI 0, NCLT 3, Spires 0). Leave-one-out on MulRan with (0.05, 0.2): 2,393 / 18 / **38**. The
  share form does not transfer either.

## 4. Ablation on KITTI and MulRan (development)

- Second landmark type: objects only is as good as or better than objects + corners. KITTI 1,715 against 1,646
  (own pairs). MulRan loop closure 2,011 against 1,957. Objects only also transfers with the Spires pair (KITTI
  1,644 / 0 / 0, MulRan loop closure 2,155 / 0 / 0, 0 control). With corners the Spires pair gives 1,183 wrong
  places on KITTI.
- Oracle top 1 on the loop-closure positives (first group of the vote within the revisit radius, position only): KITTI list 8
  99.7%, list 50 99.5% (objects + corners), 99.7% (objects only); MulRan 90.8% (list 8), 94.0% (objects + corners),
  91.2% (objects only).

## 5. What differs per data set for U

| Value | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| Object `min_points` | 6 | 6 | 4 | frozen Spires value |
| Object `link_slope` (ring spacing) | 0.012 | 0.012 | 0.04 | frozen Spires value |
| Object `ground_cell` | 2.0 | 2.0 | 1.0 | frozen Spires value |
| Query | single scan | single scan | single scan | 1 s submap (single-scan row: item A) |
| Map | 2 m keyframes, block-causal | 2 m keyframes | 2 m keyframes of 2012-01-15 | TLS virtual scans, 5 m grid |
| test2 theta / delta (own pair) | 53.6 / 12 | 82.75 / 12 | 27.75 / 2 | 18.75 / 5 |

Top-view corner values: defaults of `topview_corners.py` everywhere (range 1-40 m). No range limit had to follow
the scanner.

## A. Oxford Spires single scans (tuning, item A)

Single scans of the hand-held scanner against the v5scan maps of the candidate study (objects + top-view corners,
list of the stored scan runs, 5 hypotheses), test2 scores by `tls_lmrules.py score --variant Cs` (new variant, off
by default). Own pair (17.9, 3): 523 / 4 / 0, 0 control. Spires pair (18.8, 5): 465 / 2 / 0, 0 control. Oracle top 1:
68.8%. The 1 s submap row: 953 / 1 / 0. Why there was no single-scan row: the Spires work used 1 s submaps from the
start (the hand-held scanner moves a short way in 1 s). A single scan finds about half of what a 1 s submap finds.

## B. Ours with accumulation (rolling window)

An option of U, nothing else changed. The query reads the landmarks of earlier scans of the same drive: one view at
every 10 m of travel back to 60 m (growing horizon of Spires sections 15-16). Each view is moved into the query frame by the
scan-to-scan GICP odometry of the STD / BTC key frames (`lc.odometry`, `xs.odometry_at`; no ground truth). The views
go to the engine as `query_views`. Earlier views keep their objects and their 64 strongest top-view corners (as
Spires variant D). Older views are dropped when a query would exceed 2,000 landmarks (room of the group kernel).
The map stays the single-scan map of U. Code: `lc.Accum`, method `ours_ua`. Own pairs: KITTI (91.9, 12), MulRan
(126.25, 12), NCLT (40.0, 5). Time per query: 49 ms (MulRan loop closure) to 301 ms (NCLT, median).

## C. Baselines with one threshold for all data sets (stored test results, offline)

One threshold per baseline = the strictest of its development thresholds (KITTI loop closure, MulRan loop closure,
MulRan multi-session, NCLT), applied to the stored test results. Form (1) place / pose of positives (W); form (2) found /
near / wrong. Control answers: 0 in every common-threshold cell. Full numbers: `common_thresholds.json`.

| Method (common threshold) | KITTI loop closure (2,181 pos.) | MulRan loop closure (7,648) | MulRan multi-session | NCLT (24,168) |
|---|---|---|---|---|
| BEVPlace++ own thresholds | 2,135 / 2,119 (0); 2,242 / 16 / 2 | 6,736 / 6,732 (0); 6,963 / 4 / 0 | 2,823 / 2,586 / 47 | 19,742 / 19,405 (18); 19,872 / 355 / 9 |
| BEVPlace++ 92 | 2,039 / 2,028 (0); 2,056 / 11 / 1 | 6,736 / 6,732 (0); 6,963 / 4 / 0 | 2,082 / 2,205 / 1 | 5,034 / 4,999 (0); 5,004 / 35 / 0 |
| EgoNN 99 | 1,370 / 1,356 (0); 1,356 / 14 / 2 | 3,507 / 3,507 (0); 3,507 / 0 / 0 | 593 / 644 / 0 | 349 / 340 (0); 340 / 9 / 0 |
| Scan Context 1.0 | 0 | 0 | 0 | 0 |
| STD 0.917 | 0 | 3 | 0 | 1 |
| BTC 0.873 | 1 | 32 | 3 | 0 |
| Ours present rule (ratio 3.0 of MulRan multi-session) | 1,773 / 1,773 (0); 2,535 / 0 / 1 | 7,241 / 7,217 (0); 9,924 / 26 / 1 | 2,930 / 2,673 / 0 | 6,143 / 6,060 (0); 6,294 / 87 / 0 |

Development numbers in form (1) (own thresholds): KITTI BEVPlace++ 1,287 / 1,287 of 1,332, ours 1,179 / 1,179;
MulRan loop closure BEVPlace++ 1,753 / 1,752 of 2,269, ours 1,706 / 1,706; NCLT BEVPlace++ 7,773 / 7,687 of 9,802,
ours (car values) 2,414 / 2,405. Not included: KITTI global localisation (stage 1) and the Spires fair-test rows
(other result formats; a separate small script each). U has no test run (development only), so U has no
common-threshold test row.

## D. Planar vote (not run)

The GPU triple back-end (`gpu/backend_tri.py`) supports only `vote_dof = "gravity"` (bins in x, y, z, heading).
`vote_dof = "planar"` (bins in x, y, heading; the tuple and its hash unchanged) exists only in the processor engine
(`core/votes.py`). A run needs the processor method wired to these runners and is about 10-100 times slower per
query. This is more than small harness work, so it was not built. `triple_2d` is a different tuple (2-D, the
aerial demo) and changes the hash input. It is not an ablation of the vote.

## Reading

- The count rule transfers within a data set (own pair: more found than the present rule on KITTI, MulRan and NCLT, 0 wrong,
  0 control). The pair does not transfer across data sets. The Spires pair gives wrong places on KITTI, MulRan
  and NCLT. One common pair is safe on the four development sets but costs 92% of the NCLT answers and 86% of the
  Spires answers, and leave-one-data-set-out fails on MulRan.
- On KITTI and MulRan the top-view corners do not help (objects only is better and transfers with the Spires pair).
- Accumulation adds answers on every set (KITTI +13%, MulRan loop closure +6%, NCLT +11% over U, own pairs).

## Follow-ups (not started)

1. A threshold that depends on the chance level of the map (the excess count of negatives grows with the corner
   density), in place of one fixed theta.
2. Objects only on NCLT and Spires with U (the corners helped on NCLT in docs/nclt_diagnosis.md; not tested with
   test2).
3. Planar vote: wire the processor engine to the runners on a sample.
4. Item C for KITTI global localisation and the Spires fair-test rows.

## Freeze before the test runs (2026-12-04)

User approval: run U on all test sets, single view and accumulation. Values frozen here, before the first test run;
no change after it. Policy of 19.0 with the delta grid widened to 0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60,
80 (the KITTI and MulRan pairs sat at the end of 0-12). Calibrated per data set and task on the development runs;
MulRan loop closure (Riverside03) and across sessions (Riverside01 -> 03) apart. KITTI: one pair for global
localisation and loop closure, calibrated on the loop-closure development runs (U has no stage-1 development run).
Values in `data/work/demos/lidar_benchmarks/unified_frozen.json` (`scripts/lidar_benchmarks/u_freeze.py`).

| Data set, task | Ours (U single view): theta / delta | Development (form 2) | Ours with accumulation: theta / delta | Development (form 2) |
|---|---|---|---|---|
| KITTI (both protocols) | 41.75 / 25 | 1,677 / 0 / 0, 0 | 2.0 / 40 | 1,949 / 0 / 0, 0 |
| MulRan loop closure | 43.375 / 1 | 2,156 / 1 / 0, 0 | 56.125 / 25 | 2,228 / 21 / 0, 0 |
| MulRan across sessions | 43.125 / 40 | 1,352 / 804 / 0, 0 | 118.25 / 60 | 1,645 / 1,121 / 0, 0 |
| NCLT | 27.75 / 2 | 8,325 / 9 / 0, 0 | 31.25 / 20 | 9,297 / 234 / 0, 0 |
| Spires | 18.8 / 5 (frozen r3_C) | 953 / 1 / 0 | frozen Spires row 4 | - |

Sensor values and configs as in section 5 (`configs/lidar_benchmarks/unified.toml`). For KITTI with accumulation
theta = 2.0 is the margin alone: no negative reaches the lead of 40.

## Test results (2026-12-05; frozen pairs of commit ae95d6d; each test set run once)

Ours is the second variant on these test sets. The first variant is the vote rule, read from the stored results.
Runs: `scripts/lidar_benchmarks/u_test.sh`. Tables: `u_test_eval.py` and `u_test_tables.py`. Numbers:
`data/work/demos/lidar_benchmarks/unified_test.json`.

- Scores: the runs store the test2 score and lead of every query that has a first hypothesis, also when the pair
  refuses it. The precision-recall curve of ours therefore covers the whole range.
- Recall at 100% precision: the score is swept. For ours the score is the test2 score of the queries whose lead
  reaches delta. Form (a): right = within the place radius, false = beyond it, over the positives. Form (b):
  right = 2 m and 5 deg, false = beyond 15 m or a control answer, over all queries.
- KITTI global localisation: the stage-1 split (SemanticKITTI poses).
- STD and BTC run on key frames in loop closure (fewer positives).
- MulRan across sessions: the papers' rule counts answers 5-15 m away as wrong. Every method gives many such near
  answers on DCC and Riverside.
- Oxford Spires was not run again. Bodleian fair test: row 3 243 / 0 / 0; row 4 (accumulation) 304 / 3 / 0.
- Time: the front-end of the accumulation row is counted in the engine column (cached landmarks of the earlier
  views). The first variant ran the GPU objects front-end; U runs objects on the GPU and top-view corners with
  OpenCV on the processor.

KITTI global localisation: SemanticKITTI poses for every row (maps and evaluation; results under `kitti_baselines/sem/`). U and U with accumulation were run again on them on 2026-12-06: the same frozen variant with the right ground truth, not a new variant. Old pose file (first run, results under `kitti_baselines/runs/`): Ours 1,810 / 1,549 of 2,007 positives, 1,985 / 380 / 0 over all queries; with accumulation 1,826 / 1,555 and 2,173 / 456 / 4; BEVPlace++ 1,950 / 1,587 and 1,701 / 414 / 0 (`unified_test_kgl_oldposes.json`). KITTI loop closure: every row on SemanticKITTI (`data.Kitti.poses`, primary since 2026-12-03).

### Form (a), papers' rule: TP by place / by pose (answers, wrong); recall at 100% precision %

| Method | KITTI global loc. (2040) | KITTI loop closure (2181) | MulRan loop closure (7648) | MulRan across sessions (6520) | NCLT (24168) |
|---|---|---|---|---|---|
| Ours (U, second variant on these test sets) | 1,925 / 1,925 (1,925, 0); 94.4 | 2,031 / 2,031 (2,031, 0); 93.1 | 7,432 / 7,406 (7,432, 0); 99.1 | 4,510 / 2,765 (5,390, 880); 0.0 | 20,014 / 19,759 (20,023, 9); 45.9 |
| Ours with accumulation (second variant) | 1,926 / 1,920 (1,927, 1); 94.2 | 2,041 / 2,037 (2,041, 0); 93.6 | 7,494 / 7,435 (7,511, 17); 79.2 | 4,502 / 2,734 (5,366, 864); 0.0 | 22,317 / 21,320 (22,326, 9); 61.3 |
| Ours, vote rule (first variant) | 1,674 / 1,674 (1,674, 0); 82.1 | 1,795 / 1,795 (1,795, 0); 82.3 | 7,257 / 7,233 (7,257, 0); 94.9 | 4,170 / 2,830 (4,803, 633); 0.0 | 6,503 / 6,414 (6,503, 0); 26.9 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 |
| EgoNN | 1,838 / 1,824 (1,838, 0); 95.0 | 1,770 / 1,755 (1,770, 0); 94.0 | 6,880 / 6,880 (6,880, 0); 93.7 | 1,148 / 593 (1,210, 62); 0.6 | 5,274 / 5,202 (5,283, 9); 10.8 |
| Scan Context | 1,373 / 1,343 (1,376, 3); 21.0 | 1,410 / 1,380 (1,413, 3); 19.8 | 3,991 / 3,988 (3,991, 0); 78.5 | 2,819 / 1,457 (3,339, 520); 0.3 | 0 / 0 (0, 0); 0.0 |
| STD | 1,204 / 1,182 (1,253, 49); 8.1 | 80 / 79 (82, 2); 38.8 | 3 / 3 (3, 0); 7.2 | 55 / 40 (72, 17); 0.0 | 66 / 64 (66, 0); 0.7 |
| BTC | 986 / 985 (987, 1); 45.5 | 78 / 77 (78, 0); 37.9 | 32 / 32 (32, 0); 70.9 | 361 / 200 (371, 10); 0.5 | 230 / 226 (231, 1); 0.3 |
| KISS-Matcher (every 5th query) | 2 / 2 (2, 0); 1.7 | - | - | - | - |

### Form (b), all queries: found / near / wrong, c = control answers; recall at 100% precision %

| Method | KITTI global loc. (7135) | KITTI loop closure (17135) | MulRan loop closure (21421) | MulRan across sessions (8140) | NCLT (27970) |
|---|---|---|---|---|---|
| Ours (U, second variant on these test sets) | 2,477 / 0 / 0, c 0; 35.0 | 3,025 / 0 / 2, c 0; 17.2 | 9,872 / 26 / 0, c 2; 45.8 | 2,865 / 3,438 / 0, c 0; 35.2 | 21,053 / 279 / 3, c 1; 65.0 |
| Ours with accumulation (second variant) | 2,753 / 6 / 1, c 0; 37.8 | 3,603 / 4 / 3, c 0; 20.4 | 10,401 / 144 / 0, c 2; 48.3 | 2,890 / 3,439 / 0, c 0; 38.5 | 23,140 / 1,174 / 3, c 0; 77.0 |
| Ours, vote rule (first variant) | 2,224 / 0 / 0, c 1; 29.4 | 2,582 / 0 / 1, c 1; 14.0 | 9,954 / 26 / 1, c 0; 43.2 | 2,930 / 2,673 / 0, c 0; 36.3 | 6,676 / 93 / 0, c 0; 23.9 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 |
| EgoNN | 1,831 / 14 / 18, c 0; 20.3 | 1,755 / 15 / 20, c 0; 4.2 | 6,973 / 0 / 0, c 0; 34.2 | 593 / 644 / 0, c 0; 8.1 | 5,202 / 79 / 2, c 0; 9.2 |
| Scan Context | 1,343 / 33 / 0, c 0; 19.4 | 1,380 / 33 / 13, c 0; 7.1 | 3,988 / 3 / 0, c 0; 24.6 | 1,457 / 1,869 / 137, c 0; 11.4 | 0 / 0 / 0, c 0; 0.0 |
| STD | 1,338 / 42 / 39, c 9; 9.9 | 112 / 4 / 21, c 0; 4.6 | 3 / 0 / 0, c 0; 1.4 | 41 / 18 / 21, c 0; 0.0 | 64 / 2 / 0, c 0; 0.6 |
| BTC | 1,013 / 2 / 13, c 2; 13.1 | 95 / 2 / 11, c 1; 3.6 | 32 / 0 / 0, c 0; 3.3 | 202 / 162 / 12, c 0; 0.4 | 228 / 5 / 0, c 0; 1.8 |
| KISS-Matcher (every 5th query) | 17 / 0 / 0, c 0; 1.9 | - | - | - | - |

### Time per query (median ms: whole call; front-end / engine and decision)

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|---|
| Ours (U, second variant on these test sets) | 9.4 (4.7 / 8.8) | 15.7 (4.6 / 14.5) | 12.3 (4.1 / 7.2) | 22.5 (3.7 / 20.1) | 63.2 (31.1 / 62.3) |
| Ours with accumulation (second variant) | 84.2 (0.0 / 79.9) | 35.4 (0.0 / 35.5) | 34.8 (0.0 / 26.6) | 74.5 (0.0 / 64.3) | 256.4 (0.0 / 169.4) |
| Ours, vote rule (first variant) | 2.2 (92.8 / 1.6) | 2.7 (0.9 / 1.6) | 2.5 (0.6 / 1.8) | 3.2 (0.6 / 2.5) | 3.9 (0.6 / 3.1) |
| BEVPlace++ | 17.6 (16.5 / 0.5) | 17.1 (16.5 / 0.5) | 12.9 (12.3 / 0.5) | 13.0 (12.3 / 0.5) | 13.4 (12.6 / 0.5) |
| EgoNN | 22.2 (18.5 / 3.2) | 22.2 (18.8 / 3.2) | 18.3 (15.8 / 3.3) | 17.9 (15.8 / 0.9) | 24.6 (17.1 / 3.7) |
| Scan Context | 6.2 (2.9 / 2.9) | 6.1 (3.2 / 2.8) | 3.8 (0.9 / 2.8) | 3.9 (0.9 / 2.8) | 4.1 (1.1 / 2.8) |
| STD | 28.9 (- / -) | 23.8 (- / -) | 82.0 (- / -) | 173.2 (- / -) | 89.2 (- / -) |
| BTC | 21.1 (- / -) | 16.1 (- / -) | 43.8 (- / -) | 125.4 (- / -) | 33.8 (- / -) |
| KISS-Matcher (every 5th query) | 2882.2 (31.3 / 7.8) | - | - | - | - |

### One setting for all data sets (test)

Ours: one pair for all data sets = the largest theta and the largest delta of the frozen pairs. Single view
(43.375, 40); accumulation (118.25, 60). Baselines: the strictest development threshold, section C. Form (b) found /
near / wrong, c = control answers.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|---|
| Ours (U), common pair | 2,436 / 0 / 0, c 0 | 2,950 / 0 / 0, c 0 | 9,716 / 26 / 0, c 0 | 2,865 / 3,438 / 0, c 0 | 12,360 / 112 / 0, c 0 |
| Ours with accumulation, common pair | 2,562 / 5 / 0, c 0 | 3,234 / 4 / 0, c 0 | 9,850 / 96 / 0, c 0 | 2,890 / 3,439 / 0, c 0 | 5,950 / 113 / 0, c 0 |
| BEVPlace++ 92 | - | 2,056 / 11 / 1 | 6,963 / 4 / 0 | 2,082 / 2,205 / 1 | 5,004 / 35 / 0 |
| EgoNN 99 | - | 1,356 / 14 / 2 | 3,507 / 0 / 0 | 593 / 644 / 0 | 340 / 9 / 0 |
| Scan Context 1.0 | - | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| STD 0.917 | - | 0 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
| BTC 0.873 | - | 1 / 0 / 0 | 32 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 |

Form (a) of the common pair, ours single view: KITTI loop closure 2,024 / 2,024 of 2,181 (0 wrong); MulRan loop closure
7,376 / 7,350 of 7,648 (0); NCLT 11,903 / 11,792 of 24,168 (0). Numbers: `unified_test_common.json`.

Reading of the test results:
- With the per-data-set pairs, U finds the most in form (a) on MulRan loop closure (7,432 against 7,257 for the vote
  rule and 6,736 for BEVPlace++) and on NCLT (20,014 against 19,742 for BEVPlace++). BEVPlace++ finds more on KITTI
  loop closure (2,135 against 2,031) and on KITTI global localisation (1,996 against 1,925 on SemanticKITTI); over all
  queries U finds more on KITTI global localisation (2,477 against 2,102).
- U is not free of false answers on the test sets: KITTI loop closure 2 wrong places, MulRan loop closure 2 control
  answers, NCLT 3 wrong places and 1 control answer (single view). With the common pair, single view has 0 wrong
  places and 0 control answers on all five test sets.
- Accumulation adds answers everywhere (NCLT 21,053 -> 23,140 in form (b)). It costs 2-4 times the time per query.

Correction (2026-12-05): `u_eval.py nclt_data` read the landmark cache only from this checkout. It now also reads
the shared cache and stops when a query has no cache entry. The share-form NCLT numbers of step 3 in this document
were computed from this checkout's cache (n = 220 per query, median), so they stand. In another checkout they would
have used n = 1.

## Map-size study with U (started 2026-12-05 06:15)

`scripts/mapsize/run_all.sh` (merged from `kitti-baselines`, commit e330200) with our method = U single view
(`ours_u`, the sensor values and the frozen pair of the query's data set; distractor parts are built with the
query data set's values). The accumulation row was not added: the study's query loop would need the odometry of
the query sets. New out-of-map runs: step `x<km>` = the same 1,000 queries against the distractor parts of step
<km> only (own map removed); every answer there is a false positive, reported for every method in the column
"out-of-map answers" of `data/work/demos/mapsize/report.md`. The dry run passed on all query sets and rows (KISS-
Matcher's own-map failures of 2026-12-04 are the known memory limit). Started with `CORES=0-5`, detached; logs in
`data/work/demos/mapsize/logs/` (`run_all.log`, one log per step).
