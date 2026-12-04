# One method on all data sets (2026-12-04, development sets only)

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
