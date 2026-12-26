# Corrected truth on MulRan DCC02, Riverside02 and Sejong02, all methods (M26, 2026-12-26)

**Status.** DCC02, Riverside02 (MulRan across sessions) and Sejong02 done. Sejong02: registration run on all 18,235
queries, no subsampling. Commands that write the tables:

    env -u PYTHONPATH uv run python scripts/proof/truth_fix.py merge
    env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python scripts/proof/truth_score.py   # writes data/work/demos/proof/truth_corrected.md

**Question.** The stored truths of the query session and of the map session disagree by more than the 2 m limit
([mulran_truth_check.md](../mulran_truth_check.md); that check covered only ours and BEVPlace++, only queries with a
near answer, and one start came from our answer). What do the found / near / wrong counts of every method become
against a truth that is registered from the stored truth alone?

**Answer (DCC02, Riverside02).**

- Corrected truth for 92.6% (DCC02) and 94.5% (Riverside02) of the queries. The corrected truth is 4.15 m (DCC02,
  median) and 0.82 m (Riverside02, median; 90% value 6.27 m, maximum 12.1 m) from the stored truth, and changes by
  0.04 m (median) between neighbouring queries.
- Ours, single scan, two tests: 3,271 of the 3,422 near answers become found; **0 near answers remain on the queries
  with a corrected truth**; the 151 that remain are on queries without a corrected truth. Found 2,886 -> 6,157 of
  8,140 queries. With F: 3,257 of 3,408 near become found (2,881 -> 6,138).
- Every baseline gains too: BEVPlace++ 2,440 of 2,586 near become found (2,823 -> 5,261), 33 stay near on corrected
  queries. ImLPR, UniLGL, Scan Context keep more near answers (Riverside02: 366, 34, 75).
- **No answer becomes wrong.** No found answer of ours becomes near. Found -> near among the baselines: 1-36 per
  row (ImLPR 39 in all, Scan Context 11).
- **Rankings:** ours stays ahead of every baseline on both sequences, now by a large margin (across sessions:
  6,157 against 5,261 for BEVPlace++, was 2,886 against 2,823). Changes: on Riverside02 BEVPlace++ falls from 3rd to
  5th, behind both accumulation rows of ours; on the across-session total the accumulation (two tests) moves ahead of
  the single scan (6,164 against 6,157), Scan Context moves ahead of ImLPR (3,146 against 2,986; was 1,457 against
  1,458), and among the weakest rows SegMap 10 scans and SegMap same data move ahead of STD.

**Answer (Sejong02).**

- Corrected truth for 98.7% of the 18,235 queries. The corrected truth is 0.20 m (median; 90% value 2.93 m, maximum
  8.90 m) from the stored truth; 13.3% of the queries have an offset above 2 m. It changes by 0.03 m (median) between
  neighbouring queries.
- Ours, single scan, two tests: 1,790 of the 1,942 near answers become found; **0 near answers remain on the queries
  with a corrected truth**; the 152 that remain are on queries without a corrected truth. Found 9,579 -> 11,369 of
  18,235 queries. With F: 1,782 of 1,934 near become found (9,555 -> 11,337).
- Ours, accumulation, two tests: found 10,413 -> 12,345; 1,938 near become found, **6 found become near**, 22 near
  remain on queries with a corrected truth, 153 on the left-out queries. With F: 10,402 -> 12,330, also 6 found ->
  near and 22 near on corrected queries.
- BEVPlace++: 1,749 of 2,124 near become found (9,561 -> 11,300), 10 found become near, 228 stay near on corrected
  queries. ImLPR, UniLGL, Scan Context keep 745, 233, 210 near answers.
- **One answer becomes wrong**: ImLPR (wrong 189 -> 190). No answer of ours and of the other baselines becomes wrong.
  Four wrong answers stop being wrong: UniLGL 99 -> 97, STD 292 -> 291, SegMap 10 scans 5 -> 4.
- **Rankings:** ours, accumulation, two tests is first under both truths. BEVPlace++ falls from 4th to 5th, behind
  ours single scan with F (11,337 against 11,300; was 9,555 against 9,561). UniLGL 10 scans moves from 10th to 8th,
  EgoNN falls from 8th to 10th.

**Answer (all three sequences, DCC02 + Riverside02 + Sejong02).**

- Ours, single scan, two tests: found 12,465 -> 17,526 of 26,375 queries; 5,061 of 5,364 near become found; the 303
  near that remain are all on queries without a corrected truth. With F: 12,436 -> 17,475.
- Ours, accumulation: two tests 13,274 -> 18,509, with F 13,250 -> 18,473.
- BEVPlace++: 12,384 -> 16,561.
- Order of the found counts under the corrected truth: ours accumulation (two tests, with F), ours single scan (two
  tests, with F), BEVPlace++, Scan Context, ImLPR; the same order as under the stored truth. The only change in the
  ranking: UniLGL moves ahead of EgoNN (4,476 against 3,781; was 2,462 against 2,607).
- Answers that become wrong: 1 (ImLPR, Sejong02). Found -> near: ours 6 in each accumulation row (Sejong02), 0 in
  the single-scan rows; baselines 0-36 per row.

**Scope.** Evaluation only: no change under `src/`, no method run again, answers, thresholds and decisions are the
stored ones. The corrected truth is read only by the evaluator `truth_score.py`. Code:
[truth_fix.py](../../scripts/proof/truth_fix.py) (registration), [truth_score.py](../../scripts/proof/truth_score.py)
(scores, tables, figure), [truth_chain.sh](../../scripts/proof/truth_chain.sh) (3 processes x 2 threads). Corrected
truth files: `/media/leonard/T9/ellipse-recog/truth_fix/truth/<SEQ>.parquet` (README in that folder). Rows:
`data/work/demos/paper_tables/rows/` (two tests) and `data/work/demos/final_f/rows/` (with F); tables and JSON:
`data/work/demos/proof/truth_corrected.{md,json}`.

## 1. Terms

- **Stored truth**: the truth of every stored table (MulRan `global_pose.csv`, base-to-Ouster transform, scan stamp
  interpolation; `data.Mulran.poses`).
- **Corrected truth**: the pose of the query scan registered to the map session (section 2), where the quality test
  passes. Else the query has **no corrected truth** and is scored with the stored truth, counted apart ("left out").
- **Found**: answer within 2 m and 5 deg (full 3-D angle) of the truth. **Wrong**: more than 15 m. **Near**: every
  other answer. **Refused**: no answer. Limits unchanged.
- **Queries**: the own test queries of the rows (DCC02 3,214, Riverside02 4,926, Sejong02 18,235). Every method
  answers the same queries.
- **Methods**: ours single scan and accumulation, each with two tests (S >= 3 and G >= 3, docs/paper_tables.md) and
  with the third test F (F >= 3.7, docs/final_design_f.md; same estimate, F only refuses more); every baseline of
  docs/paper_tables.md (STD on Sejong02: map in 5 shards, threshold 0.8289, as numbers.md D3).
- **Fitness**: share of the query points (0.25 m voxels) with a map point within 0.5 m.

## 2. Method of the corrected truth

- **Local map**: map-session keyframes (one per 2 m of path) within 30 m (horizontal) of the stored query truth, each
  placed with the map session's stored truth, merged and cut to 80 m, 0.25 m voxels. Query: the scan as the methods
  read it (sensor frame, points within 1 m removed), 0.25 m voxels.
- **Start (a)**: the stored truth. **Start (b)**: a grid search around the stored truth: query shifted on a 0.5 m grid
  within +-12 m, heading -2 / 0 / +2 deg; score = share of query points (0.5 m voxels, ground left out: points above
  1.2 m below the sensor) in an occupied 0.5 m map voxel (occupancy grown by one voxel in x and y). No answer of any
  method is used.
- **GICP** (small_gicp), the three stages of the existing check: voxels 1.0 m / correspondences within 5 m (40
  iterations), 0.5 m / 2 m (30), 0.25 m / 1 m (30); from both starts. Corrected pose = the end pose with the higher
  fitness.
- **Quality test** (all must hold): both starts end within 0.5 m and 1 deg (the rule of the existing check);
  fitness >= 0.5; a map keyframe within 15 m of the registered position. Thresholds fixed before any method was
  scored.
- **Differences from the existing check**: a local map of many map scans instead of the one map scan nearest to the
  answer; start (b) from a grid search around the stored truth instead of from our answer; every query, not only
  queries with a near answer; a fitness and a coverage condition added. With the dense local map the fitness is high
  (median 0.96-0.98 after registration), so the agreement of the two starts is the test that rejects.

## 3. Results

Tables written by `truth_score.py`. The ranking rows of the set "DCC02 + Riverside02 + Sejong02" are the sums of the
per-sequence rows, added by hand.

## Corrected truth per sequence

| Sequence | Queries | With corrected truth | Starts disagree | Low fitness | No map keyframe within 15 m of the registration | No map keyframe within 30 m of the stored truth | Other |
|---|---|---|---|---|---|---|---|
| DCC02 | 3,214 | 2,975 (92.6%) | 195 | 6 | 22 | 16 | 0 |
| Riverside02 | 4,926 | 4,653 (94.5%) | 4 | 17 | 0 | 252 | 0 |
| Sejong02 | 18,235 | 18,005 (98.7%) | 172 | 58 | 0 | 0 | 0 |

| Sequence | Offset corrected - stored, horizontal, median / 90% / max (m) | Share above 2 m | Offset z median (m) | Heading offset, median of abs (deg) | Rotation offset 90% (deg) | Fitness at stored / corrected truth (median) | Start (a) moved (median m) | Map keyframes used (median) |
|---|---|---|---|---|---|---|---|---|
| DCC02 | 4.15 / 6.52 / 7.40 | 74.6% | -0.01 | 0.31 | 1.98 | 0.57 / 0.96 | 4.18 | 69 |
| Riverside02 | 0.82 / 6.27 / 12.08 | 28.1% | 0.14 | 0.40 | 2.34 | 0.83 / 0.98 | 0.86 | 42 |
| Sejong02 | 0.20 / 2.93 / 8.90 | 13.3% | 0.04 | 0.18 | 1.76 | 0.92 / 0.96 | 0.22 | 23 |

| Sequence | Neighbour pairs (within 5 m of path) | Change of the offset between neighbours, median / 90% / 99% (m) | Pairs above 1 m |
|---|---|---|---|
| DCC02 | 2,957 | 0.043 / 0.123 / 0.548 | 4 |
| Riverside02 | 4,652 | 0.041 / 0.099 / 0.293 | 2 |
| Sejong02 | 17,989 | 0.032 / 0.081 / 0.216 | 22 |

| Sequence | Existing check | Counted there | Also with corrected truth here | Position difference, median / 90% / max (m) | Rotation difference, median (deg) | Above 0.5 m | Above 2 m | Counted there, no corrected truth here |
|---|---|---|---|---|---|---|---|---|
| DCC02 | sample (section 2) | 129 | 123 | 0.14 / 0.28 / 0.95 | 0.74 | 4 | 0 | 6 |
| DCC02 | every near answer (section 4) | 2,078 | 1,948 | 0.14 / 0.31 / 1.23 | 0.64 | 36 | 0 | 130 |
| Riverside02 | sample (section 2) | 132 | 132 | 0.08 / 0.16 / 0.55 | 0.94 | 1 | 0 | 0 |
| Riverside02 | every near answer (section 4) | 1,333 | 1,332 | 0.08 / 0.14 / 0.55 | 0.94 | 2 | 0 | 1 |
| Sejong02 | sample (section 2) | 131 | 126 | 0.09 / 0.15 / 0.20 | 0.77 | 0 | 0 | 5 |
| Sejong02 | every near answer (section 4) | 2,285 | 2,228 | 0.09 / 0.17 / 1.56 | 0.75 | 3 | 0 | 57 |

## Every method against both truths

Found / near / wrong among the answers. Stored = stored truth, every query. Corrected = corrected truth on the queries that have one, plus the stored truth on the queries left out. The columns in the middle split this: the queries with a corrected truth under both truths, and the left-out queries.

| Method | Sequence | Answers | Stored truth | Corrected truth | With corrected truth: stored -> corrected | Left out (stored truth) | Near -> found | Found -> near | New wrong |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | DCC02 | 2,799 | 673 / 2,126 / 0 | 2,649 / 150 / 0 | 656 / 1,976 / 0 -> 2,632 / 0 / 0 | 17 / 150 / 0 | 1,976 | 0 | 0 |
| Ours, single scan, two tests | Riverside02 | 3,509 | 2,213 / 1,296 / 0 | 3,508 / 1 / 0 | 2,213 / 1,295 / 0 -> 3,508 / 0 / 0 | 0 / 1 / 0 | 1,295 | 0 | 0 |
| Ours, single scan, two tests | Sejong02 | 11,521 | 9,579 / 1,942 / 0 | 11,369 / 152 / 0 | 9,565 / 1,790 / 0 -> 11,355 / 0 / 0 | 14 / 152 / 0 | 1,790 | 0 | 0 |
| Ours, single scan, with F | DCC02 | 2,784 | 672 / 2,112 / 0 | 2,634 / 150 / 0 | 655 / 1,962 / 0 -> 2,617 / 0 / 0 | 17 / 150 / 0 | 1,962 | 0 | 0 |
| Ours, single scan, with F | Riverside02 | 3,505 | 2,209 / 1,296 / 0 | 3,504 / 1 / 0 | 2,209 / 1,295 / 0 -> 3,504 / 0 / 0 | 0 / 1 / 0 | 1,295 | 0 | 0 |
| Ours, single scan, with F | Sejong02 | 11,489 | 9,555 / 1,934 / 0 | 11,337 / 152 / 0 | 9,541 / 1,782 / 0 -> 11,323 / 0 / 0 | 14 / 152 / 0 | 1,782 | 0 | 0 |
| Ours, accumulation, two tests | DCC02 | 2,950 | 703 / 2,247 / 0 | 2,772 / 178 / 0 | 678 / 2,075 / 0 -> 2,747 / 6 / 0 | 25 / 172 / 0 | 2,069 | 0 | 0 |
| Ours, accumulation, two tests | Riverside02 | 3,399 | 2,158 / 1,241 / 0 | 3,392 / 7 / 0 | 2,158 / 1,240 / 0 -> 3,392 / 6 / 0 | 0 / 1 / 0 | 1,234 | 0 | 0 |
| Ours, accumulation, two tests | Sejong02 | 12,520 | 10,413 / 2,107 / 0 | 12,345 / 175 / 0 | 10,352 / 1,954 / 0 -> 12,284 / 22 / 0 | 61 / 153 / 0 | 1,938 | 6 | 0 |
| Ours, accumulation, with F | DCC02 | 2,942 | 695 / 2,247 / 0 | 2,764 / 178 / 0 | 670 / 2,075 / 0 -> 2,739 / 6 / 0 | 25 / 172 / 0 | 2,069 | 0 | 0 |
| Ours, accumulation, with F | Riverside02 | 3,386 | 2,153 / 1,233 / 0 | 3,379 / 7 / 0 | 2,153 / 1,232 / 0 -> 3,379 / 6 / 0 | 0 / 1 / 0 | 1,226 | 0 | 0 |
| Ours, accumulation, with F | Sejong02 | 12,505 | 10,402 / 2,103 / 0 | 12,330 / 175 / 0 | 10,341 / 1,950 / 0 -> 12,269 / 22 / 0 | 61 / 153 / 0 | 1,934 | 6 | 0 |
| BEVPlace++ | DCC02 | 2,241 | 652 / 1,589 / 0 | 2,127 / 114 / 0 | 634 / 1,475 / 0 -> 2,109 / 0 / 0 | 18 / 114 / 0 | 1,475 | 0 | 0 |
| BEVPlace++ | Riverside02 | 3,215 | 2,171 / 997 / 47 | 3,134 / 34 / 47 | 2,171 / 996 / 47 -> 3,134 / 33 / 47 | 0 / 1 / 0 | 965 | 2 | 0 |
| BEVPlace++ | Sejong02 | 12,149 | 9,561 / 2,124 / 464 | 11,300 / 385 / 464 | 9,553 / 1,967 / 463 -> 11,292 / 228 / 463 | 8 / 157 / 1 | 1,749 | 10 | 0 |
| EgoNN | DCC02 | 644 | 178 / 466 / 0 | 621 / 23 / 0 | 172 / 443 / 0 -> 615 / 0 / 0 | 6 / 23 / 0 | 443 | 0 | 0 |
| EgoNN | Riverside02 | 593 | 415 / 178 / 0 | 593 / 0 / 0 | 415 / 178 / 0 -> 593 / 0 / 0 | 0 / 0 / 0 | 178 | 0 | 0 |
| EgoNN | Sejong02 | 2,673 | 2,014 / 655 / 4 | 2,567 / 102 / 4 | 2,002 / 561 / 4 -> 2,555 / 8 / 4 | 12 / 94 / 0 | 555 | 2 | 0 |
| ImLPR | DCC02 | 1,510 | 277 / 1,233 / 0 | 1,409 / 101 / 0 | 267 / 1,159 / 0 -> 1,399 / 27 / 0 | 10 / 74 / 0 | 1,135 | 3 | 0 |
| ImLPR | Riverside02 | 2,003 | 1,181 / 762 / 60 | 1,577 / 366 / 60 | 1,181 / 762 / 60 -> 1,577 / 366 / 60 | 0 / 0 / 0 | 432 | 36 | 0 |
| ImLPR | Sejong02 | 8,515 | 6,471 / 1,855 / 189 | 7,580 / 745 / 190 | 6,465 / 1,716 / 189 -> 7,574 / 606 / 190 | 6 / 139 / 0 | 1,137 | 28 | 1 |
| UniLGL | DCC02 | 1,440 | 252 / 1,188 / 0 | 1,327 / 113 / 0 | 241 / 1,104 / 0 -> 1,316 / 29 / 0 | 11 / 84 / 0 | 1,076 | 1 | 0 |
| UniLGL | Riverside02 | 969 | 710 / 258 / 1 | 934 / 34 / 1 | 710 / 258 / 1 -> 934 / 34 / 1 | 0 / 0 / 0 | 226 | 2 | 0 |
| UniLGL | Sejong02 | 2,545 | 1,500 / 946 / 99 | 2,215 / 233 / 97 | 1,498 / 858 / 99 -> 2,213 / 145 / 97 | 2 / 88 / 0 | 717 | 2 | 0 |
| UniLGL, 10 scans | DCC02 | 1,675 | 345 / 1,330 / 0 | 1,547 / 128 / 0 | 332 / 1,230 / 0 -> 1,534 / 28 / 0 | 13 / 100 / 0 | 1,202 | 0 | 0 |
| UniLGL, 10 scans | Riverside02 | 1,221 | 893 / 325 / 3 | 1,185 / 33 / 3 | 893 / 325 / 3 -> 1,185 / 33 / 3 | 0 / 0 / 0 | 293 | 1 | 0 |
| UniLGL, 10 scans | Sejong02 | 3,035 | 1,895 / 1,120 / 20 | 2,802 / 213 / 20 | 1,892 / 1,021 / 20 -> 2,799 / 114 / 20 | 3 / 99 / 0 | 908 | 1 | 0 |
| Scan Context | DCC02 | 1,855 | 442 / 1,413 / 0 | 1,750 / 105 / 0 | 429 / 1,314 / 0 -> 1,737 / 6 / 0 | 13 / 99 / 0 | 1,308 | 0 | 0 |
| Scan Context | Riverside02 | 1,608 | 1,015 / 456 / 137 | 1,396 / 75 / 137 | 1,015 / 456 / 137 -> 1,396 / 75 / 137 | 0 / 0 / 0 | 392 | 11 | 0 |
| Scan Context | Sejong02 | 8,780 | 7,085 / 1,538 / 157 | 8,413 / 210 / 157 | 7,078 / 1,387 / 157 -> 8,406 / 59 / 157 | 7 / 151 / 0 | 1,332 | 4 | 0 |
| STD | DCC02 | 1 | 0 / 1 / 0 | 1 / 0 / 0 | 0 / 1 / 0 -> 1 / 0 / 0 | 0 / 0 / 0 | 1 | 0 | 0 |
| STD | Riverside02 | 79 | 41 / 17 / 21 | 53 / 5 / 21 | 41 / 17 / 21 -> 53 / 5 / 21 | 0 / 0 / 0 | 12 | 0 | 0 |
| STD | Sejong02 | 1,727 | 967 / 468 / 292 | 1,267 / 169 / 291 | 967 / 420 / 292 -> 1,267 / 121 / 291 | 0 / 48 / 0 | 311 | 11 | 0 |
| BTC | DCC02 | 149 | 26 / 123 / 0 | 145 / 4 / 0 | 26 / 119 / 0 -> 145 / 0 / 0 | 0 / 4 / 0 | 119 | 0 | 0 |
| BTC | Riverside02 | 227 | 176 / 39 / 12 | 215 / 0 / 12 | 176 / 39 / 12 -> 215 / 0 / 12 | 0 / 0 / 0 | 39 | 0 | 0 |
| BTC | Sejong02 | 2,781 | 1,929 / 821 / 31 | 2,677 / 73 / 31 | 1,929 / 750 / 31 -> 2,677 / 2 / 31 | 0 / 71 / 0 | 748 | 0 | 0 |
| SegMap native | DCC02 | 102 | 8 / 94 / 0 | 74 / 28 / 0 | 6 / 89 / 0 -> 72 / 23 / 0 | 2 / 5 / 0 | 66 | 0 | 0 |
| SegMap native | Riverside02 | 169 | 76 / 93 / 0 | 155 / 14 / 0 | 76 / 93 / 0 -> 155 / 14 / 0 | 0 / 0 / 0 | 79 | 0 | 0 |
| SegMap native | Sejong02 | 157 | 54 / 86 / 17 | 67 / 73 / 17 | 54 / 71 / 15 -> 67 / 58 / 15 | 0 / 15 / 2 | 14 | 1 | 0 |
| SegMap, same data | DCC02 | 68 | 1 / 67 / 0 | 58 / 10 / 0 | 1 / 60 / 0 -> 58 / 3 / 0 | 0 / 7 / 0 | 57 | 0 | 0 |
| SegMap, same data | Riverside02 | 46 | 18 / 28 / 0 | 41 / 5 / 0 | 18 / 28 / 0 -> 41 / 5 / 0 | 0 / 0 / 0 | 23 | 0 | 0 |
| SegMap, same data | Sejong02 | 72 | 33 / 29 / 10 | 44 / 18 / 10 | 33 / 23 / 6 -> 44 / 12 / 6 | 0 / 6 / 4 | 11 | 0 | 0 |
| SegMap, 10 scans | DCC02 | 116 | 11 / 104 / 1 | 98 / 17 / 1 | 11 / 95 / 1 -> 98 / 8 / 1 | 0 / 9 / 0 | 88 | 1 | 0 |
| SegMap, 10 scans | Riverside02 | 110 | 38 / 71 / 1 | 100 / 9 / 1 | 38 / 71 / 1 -> 100 / 9 / 1 | 0 / 0 / 0 | 62 | 0 | 0 |
| SegMap, 10 scans | Sejong02 | 35 | 14 / 16 / 5 | 18 / 13 / 4 | 14 / 10 / 5 -> 18 / 7 / 4 | 0 / 6 / 0 | 5 | 1 | 0 |

## Ranking by found answers (corrected column against stored column)

| Set | Rank | Stored truth: method (found) | Corrected truth: method (found) |
|---|---|---|---|
| DCC02 | 1 | Ours, accumulation, two tests (703) | Ours, accumulation, two tests (2,772) |
| DCC02 | 2 | Ours, accumulation, with F (695) | Ours, accumulation, with F (2,764) |
| DCC02 | 3 | Ours, single scan, two tests (673) | Ours, single scan, two tests (2,649) |
| DCC02 | 4 | Ours, single scan, with F (672) | Ours, single scan, with F (2,634) |
| DCC02 | 5 | BEVPlace++ (652) | BEVPlace++ (2,127) |
| DCC02 | 6 | Scan Context (442) | Scan Context (1,750) |
| DCC02 | 7 | UniLGL, 10 scans (345) | UniLGL, 10 scans (1,547) |
| DCC02 | 8 | ImLPR (277) | ImLPR (1,409) |
| DCC02 | 9 | UniLGL (252) | UniLGL (1,327) |
| DCC02 | 10 | EgoNN (178) | EgoNN (621) |
| DCC02 | 11 | BTC (26) | BTC (145) |
| DCC02 | 12 | SegMap, 10 scans (11) | SegMap, 10 scans (98) |
| DCC02 | 13 | SegMap native (8) | SegMap native (74) |
| DCC02 | 14 | SegMap, same data (1) | SegMap, same data (58) |
| DCC02 | 15 | STD (0) | STD (1) |
| Riverside02 | 1 | Ours, single scan, two tests (2,213) | Ours, single scan, two tests (3,508) |
| Riverside02 | 2 | Ours, single scan, with F (2,209) | Ours, single scan, with F (3,504) |
| Riverside02 | 3 | BEVPlace++ (2,171) | Ours, accumulation, two tests (3,392) |
| Riverside02 | 4 | Ours, accumulation, two tests (2,158) | Ours, accumulation, with F (3,379) |
| Riverside02 | 5 | Ours, accumulation, with F (2,153) | BEVPlace++ (3,134) |
| Riverside02 | 6 | ImLPR (1,181) | ImLPR (1,577) |
| Riverside02 | 7 | Scan Context (1,015) | Scan Context (1,396) |
| Riverside02 | 8 | UniLGL, 10 scans (893) | UniLGL, 10 scans (1,185) |
| Riverside02 | 9 | UniLGL (710) | UniLGL (934) |
| Riverside02 | 10 | EgoNN (415) | EgoNN (593) |
| Riverside02 | 11 | BTC (176) | BTC (215) |
| Riverside02 | 12 | SegMap native (76) | SegMap native (155) |
| Riverside02 | 13 | STD (41) | SegMap, 10 scans (100) |
| Riverside02 | 14 | SegMap, 10 scans (38) | STD (53) |
| Riverside02 | 15 | SegMap, same data (18) | SegMap, same data (41) |
| MulRan across sessions (DCC02 + Riverside02) | 1 | Ours, single scan, two tests (2,886) | Ours, accumulation, two tests (6,164) |
| MulRan across sessions (DCC02 + Riverside02) | 2 | Ours, single scan, with F (2,881) | Ours, single scan, two tests (6,157) |
| MulRan across sessions (DCC02 + Riverside02) | 3 | Ours, accumulation, two tests (2,861) | Ours, accumulation, with F (6,143) |
| MulRan across sessions (DCC02 + Riverside02) | 4 | Ours, accumulation, with F (2,848) | Ours, single scan, with F (6,138) |
| MulRan across sessions (DCC02 + Riverside02) | 5 | BEVPlace++ (2,823) | BEVPlace++ (5,261) |
| MulRan across sessions (DCC02 + Riverside02) | 6 | ImLPR (1,458) | Scan Context (3,146) |
| MulRan across sessions (DCC02 + Riverside02) | 7 | Scan Context (1,457) | ImLPR (2,986) |
| MulRan across sessions (DCC02 + Riverside02) | 8 | UniLGL, 10 scans (1,238) | UniLGL, 10 scans (2,732) |
| MulRan across sessions (DCC02 + Riverside02) | 9 | UniLGL (962) | UniLGL (2,261) |
| MulRan across sessions (DCC02 + Riverside02) | 10 | EgoNN (593) | EgoNN (1,214) |
| MulRan across sessions (DCC02 + Riverside02) | 11 | BTC (202) | BTC (360) |
| MulRan across sessions (DCC02 + Riverside02) | 12 | SegMap native (84) | SegMap native (229) |
| MulRan across sessions (DCC02 + Riverside02) | 13 | SegMap, 10 scans (49) | SegMap, 10 scans (198) |
| MulRan across sessions (DCC02 + Riverside02) | 14 | STD (41) | SegMap, same data (99) |
| MulRan across sessions (DCC02 + Riverside02) | 15 | SegMap, same data (19) | STD (54) |
| Sejong02 | 1 | Ours, accumulation, two tests (10,413) | Ours, accumulation, two tests (12,345) |
| Sejong02 | 2 | Ours, accumulation, with F (10,402) | Ours, accumulation, with F (12,330) |
| Sejong02 | 3 | Ours, single scan, two tests (9,579) | Ours, single scan, two tests (11,369) |
| Sejong02 | 4 | BEVPlace++ (9,561) | Ours, single scan, with F (11,337) |
| Sejong02 | 5 | Ours, single scan, with F (9,555) | BEVPlace++ (11,300) |
| Sejong02 | 6 | Scan Context (7,085) | Scan Context (8,413) |
| Sejong02 | 7 | ImLPR (6,471) | ImLPR (7,580) |
| Sejong02 | 8 | EgoNN (2,014) | UniLGL, 10 scans (2,802) |
| Sejong02 | 9 | BTC (1,929) | BTC (2,677) |
| Sejong02 | 10 | UniLGL, 10 scans (1,895) | EgoNN (2,567) |
| Sejong02 | 11 | UniLGL (1,500) | UniLGL (2,215) |
| Sejong02 | 12 | STD (967) | STD (1,267) |
| Sejong02 | 13 | SegMap native (54) | SegMap native (67) |
| Sejong02 | 14 | SegMap, same data (33) | SegMap, same data (44) |
| Sejong02 | 15 | SegMap, 10 scans (14) | SegMap, 10 scans (18) |
| DCC02 + Riverside02 + Sejong02 | 1 | Ours, accumulation, two tests (13,274) | Ours, accumulation, two tests (18,509) |
| DCC02 + Riverside02 + Sejong02 | 2 | Ours, accumulation, with F (13,250) | Ours, accumulation, with F (18,473) |
| DCC02 + Riverside02 + Sejong02 | 3 | Ours, single scan, two tests (12,465) | Ours, single scan, two tests (17,526) |
| DCC02 + Riverside02 + Sejong02 | 4 | Ours, single scan, with F (12,436) | Ours, single scan, with F (17,475) |
| DCC02 + Riverside02 + Sejong02 | 5 | BEVPlace++ (12,384) | BEVPlace++ (16,561) |
| DCC02 + Riverside02 + Sejong02 | 6 | Scan Context (8,542) | Scan Context (11,559) |
| DCC02 + Riverside02 + Sejong02 | 7 | ImLPR (7,929) | ImLPR (10,566) |
| DCC02 + Riverside02 + Sejong02 | 8 | UniLGL, 10 scans (3,133) | UniLGL, 10 scans (5,534) |
| DCC02 + Riverside02 + Sejong02 | 9 | EgoNN (2,607) | UniLGL (4,476) |
| DCC02 + Riverside02 + Sejong02 | 10 | UniLGL (2,462) | EgoNN (3,781) |
| DCC02 + Riverside02 + Sejong02 | 11 | BTC (2,131) | BTC (3,037) |
| DCC02 + Riverside02 + Sejong02 | 12 | STD (1,008) | STD (1,321) |
| DCC02 + Riverside02 + Sejong02 | 13 | SegMap native (138) | SegMap native (296) |
| DCC02 + Riverside02 + Sejong02 | 14 | SegMap, 10 scans (63) | SegMap, 10 scans (216) |
| DCC02 + Riverside02 + Sejong02 | 15 | SegMap, same data (52) | SegMap, same data (143) |


![Offset of the corrected truth](figs/truth_offset.png)

Notes on the tables:

- **Rejected queries.** DCC02: 195 queries where the starts disagree, on 29 stretches; in 96% of them start (b)
  ends with the higher fitness (median 0.97 against 0.73 for start (a)), that is start (a) stopped in a local
  minimum about 5.8 m (median) from start (b). They are left out (no corrected truth), not repaired. 38 DCC02 and
  252 Riverside02 queries have no map keyframe within 30 m of the stored truth or 15 m of the registration (parts
  of the query drive the map session did not drive); the methods answer almost none of them. Sejong02: 172 queries
  where the starts disagree and 58 with low fitness; every Sejong02 query has a map keyframe within both limits.
- **Smoothness.** Between neighbouring queries (within 5 m of path) the offset changes by 0.04 m (median), 0.10-0.12 m
  (90%), and by more than 1 m in 6 of 7,609 pairs (DCC02, Riverside02). Sejong02: 0.03 m (median), 0.08 m (90%), more
  than 1 m in 22 of 17,989 pairs. The curve in the figure repeats on Riverside02 where the drive
  passes the same road twice (out and back).
- **Existing check.** Where both have a registration, the two agree within 0.14 m (DCC02), 0.08 m (Riverside02) and
  0.09 m (Sejong02), median; none differs by more than 2 m. 130 DCC02 and 57 Sejong02 queries that the existing check
  counted have no corrected truth here (rejected by the quality test above).
- **Found answers move little.** Of the found answers against the stored truth on queries with a corrected truth,
  ours keeps all on DCC02 and Riverside02 and loses 6 to near on Sejong02 (accumulation, two tests and with F);
  baselines lose 0-36 per row to near (their answers were 1-2 m off the stored truth and are more
  than 2 m off the corrected one, or their heading is off by more than 5 deg).
- **Wrong answers.** On DCC02 and Riverside02 no answer of any method crosses the 15 m line. On Sejong02 one answer
  of ImLPR becomes wrong (189 -> 190), and three wrong answers come within 15 m of the corrected truth (UniLGL 2,
  STD 1, SegMap 10 scans 1). Ours has no wrong answer under either truth.

## 4. Limits

- The registration shows that the two sessions' truths disagree locally; it does not show which session is off. Only
  the relative offset matters for the scores.
- GICP can converge to the same wrong pose from both starts in a repeated scene. Both starts come from the stored
  truth, start (b) from a search over +-12 m; the agreement and the fitness (median 0.96-0.98) make this rare but do
  not exclude it.
- The corrected rotation replaces the stored rotation; the heading offset is small (median of the absolute value
  0.18-0.40 deg; 90% of the full rotation offset below 1.8-2.3 deg).
- The left-out queries (7.4% DCC02, 5.5% Riverside02, 1.3% Sejong02) keep the stored truth. The near answers of ours
  single scan that remain (151 with two tests on DCC02 + Riverside02, 303 on all three sequences) are all on them.
  Ours accumulation keeps 22 near answers on Sejong02 queries with a corrected truth (two tests and with F).
- Open on Sejong02: the ImLPR answer that becomes wrong, the 6 found answers of ours accumulation that become near,
  and the near answers that remain on queries with a corrected truth (ours accumulation 22, BEVPlace++ 228, ImLPR
  606). This document does not examine them.
