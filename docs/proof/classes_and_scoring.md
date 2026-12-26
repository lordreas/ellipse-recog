# Error bands, other class definitions and planar scoring, every method on the car sets and forests (2026-12-26)

**Status.** Done for the six car test sets (KITTI global localisation, KITTI loop closure, MulRan loop closure,
MulRan across sessions, NCLT, MulRan Sejong) and the two forest sets. Boreas Road Trip is not part of this file.
Command that writes the tables:

    env -u PYTHONPATH OMP_NUM_THREADS=2 uv run python scripts/proof/classes_and_scoring.py   # data/work/demos/proof/classes_scoring.{md,json}

**Questions** (review analyses A2 and A4).

1. A2: the headline "1 wrong answer" rests on our classes: found within 2 m and 5 deg, near not false, wrong beyond
   15 m. How are the answers of every method spread over the translation error, and does the order of the methods
   change when near counts as false or when the wrong line moves to 10 m or 30 m?
2. A4: the pose check is in 3-D. BEVPlace++ and MapClosures estimate x, y and yaw only. Does a check on x, y and yaw
   change the counts or the order of the methods?

**Answer (A2).**

- Translation error bands, stored truth: no answer of ours lies between 15 and 30 m on any set. Beyond 30 m: MulRan
  loop closure DCC03 / 2795 (197 m) in both single-scan rows, and KITTI loop closure 08 / 913 (68 m) in the
  accumulation row with two tests (F removes it). No other answer of ours is more than 15 m off. Near answers of ours lie at 2-5 m and 5-15 m on MulRan
  across sessions (2,004 and 1,418, single scan) and Sejong (1,099 and 843). On NCLT 243 of 268 near answers
  (accumulation 1,248 of 1,567) are within 2 m with more than 5 deg.
- Under the corrected truth (DCC02, Riverside02, Sejong02) the near answers of ours fall to 151 (across sessions,
  single scan) and 152 (Sejong02). Of these 127 and 150 lie at 5-15 m, all on queries without a corrected truth.
- **Near counted as false, stored truth, sum of the six sets: ours single scan (two tests) 5,660 false answers,
  BEVPlace++ 5,620.** BEVPlace++ has fewer false answers than ours under this definition. With the corrected truth
  on the three sequences: ours 599, BEVPlace++ 1,443. Found answers do not change with the class definition (stored
  truth: ours 48,637, BEVPlace++ 43,563).
- **The order by false answers changes under (ii).** Values (i) -> (ii); "behind" = more false answers. Pairs tied
  under (i) are named where the tie becomes an order. Section 5, "Key rows" and "Order changes", gives every row.
  - KITTI global localisation: ours single scan 0 -> 0, ahead of every baseline. Ours accumulation 0 -> 14: behind
    BEVPlace++ (0 -> 13, tied under (i)), MapClosures native (3 -> 7) and same data (0 -> 5).
  - KITTI loop closure: ours single scan 0 -> 0, ahead of every baseline. Ours accumulation 1 -> 16: behind
    MapClosures native (1 -> 12, tied under (i)), BTC, SegMap same data and SegMap 10 scans; ahead of BEVPlace++
    (2 -> 18) and, new, of UniLGL (0 -> 36).
  - MulRan loop closure: ours single scan 1 -> 28 and accumulation 0 -> 121, behind EgoNN (0 -> 0) and BEVPlace++
    (0 -> 4) under (ii); the single scan is behind both under (i) too (1 against 0), the accumulation was tied with
    them. Ours single scan moves ahead of MapClosures native (0 -> 385) and SegMap native (0 -> 55) and falls behind
    SegMap 10 scans (2 -> 22); ours accumulation falls behind SegMap 10 scans and SegMap same data (7 -> 114).
  - MulRan across sessions, stored truth: every row of ours (single scan 0 -> 3,422) falls behind BEVPlace++
    (47 -> 2,633), MapClosures same data (1 -> 2,614), ImLPR (60 -> 2,055), Scan Context (137 -> 2,006), both UniLGL
    rows, STD, BTC and SegMap 10 scans, and loses the tie with EgoNN (0 -> 644). Corrected truth: ours single scan
    0 -> 151, accumulation 0 -> 185, ahead of BEVPlace++ (47 -> 195), ImLPR (527), Scan Context (317) and MapClosures
    (372, 366); behind UniLGL (1 -> 148), STD (21 -> 26), BTC (12 -> 16), SegMap 10 scans (2 -> 28), the
    accumulation also behind UniLGL 10 scans (3 -> 164); the ties with EgoNN (23) and SegMap native and same data
    (42, 15) become orders with ours behind. These rows find 54-2,732 queries against 6,157.
  - NCLT: ours single scan 0 -> 268, ahead of BEVPlace++ (9 -> 364), behind EgoNN (2 -> 81). Ours accumulation
    0 -> 1,567: behind BEVPlace++, EgoNN, ImLPR (5 -> 494), UniLGL (26 -> 1,016) and UniLGL 10 scans (9 -> 819).
  - MulRan Sejong, stored truth: ours single scan 0 -> 1,942, behind Scan Context (157 -> 1,695), EgoNN, BTC, both
    UniLGL rows, STD and the SegMap rows; ahead of BEVPlace++ (464 -> 2,588) and ImLPR (189 -> 2,044). Ours
    accumulation 0 -> 2,107, also behind ImLPR. Corrected truth: ours 0 -> 152 (accumulation 175), ahead of
    BEVPlace++ (849), ImLPR (935), Scan Context (367), UniLGL (330, 233) and STD (460); behind EgoNN (4 -> 106),
    BTC (31 -> 104) and the three SegMap rows (18-90); the ties with MapClosures native (106) and same data (72)
    become orders with ours behind.
- **Wrong line at 10 m**: the only change for ours is MulRan across sessions under the stored truth: 218 (single
  scan) and 211 (accumulation) answers lie at 10-15 m, more than BEVPlace++ (209). Under the corrected truth 1 and 1
  remain. **Wrong line at 30 m**: no change for ours on any set; among baselines 0-2 pairs per set change.

**Answer (A4).**

- Planar = x, y and yaw only (definition in section 1). It never lowers a found count and never raises a wrong
  count (the horizontal distance is at most the 3-D distance; the yaw error is at most the full rotation angle).
- **Order by found answers: one change among the rows of ours and the baselines.** MulRan Sejong, stored truth: ours
  single scan with F moves ahead of BEVPlace++ (9,573 against 9,570; 3-D: 9,555 against 9,561). Among baselines,
  NCLT: MapClosures native moves ahead of UniLGL and UniLGL 10 scans (6,588 -> 11,377), MapClosures same data ahead of
  EgoNN (3,763 -> 6,098). No other set changes order.
- Gains under planar scoring: BEVPlace++ +1 to +94 found per set (NCLT 19,872 -> 19,966); ours single scan +0 to +156
  (NCLT 20,858 -> 21,014), ours accumulation up to +1,032 (NCLT 22,105 -> 23,137); MapClosures native NCLT +4,789,
  MapClosures same data NCLT +2,335 and MulRan loop closure +218. Ours single scan and accumulation (two tests) stay
  ahead of every baseline in found answers on every set, as in 3-D.
- Order by false answers (paper's classes) under planar scoring: no change for ours; NCLT two baseline pairs change
  (MapClosures native 15 -> 5 wrong).
- Planar scoring with near counted as false: the changes of (ii) stay. Differences: KITTI loop closure, ours
  accumulation (15) falls behind BEVPlace++ (12); NCLT, ours accumulation (535) is no longer behind UniLGL (834) and
  UniLGL 10 scans (722), still behind BEVPlace++ (270); ours single scan on NCLT 112 against BEVPlace++ 270.
- Forests (rows stored, paper_tables.md 8): with the same answers, BEVPlace++ retrained gains 17 found on Venman
  (311 -> 328) and 28 on DigiForests (315 -> 343); its R100 rises from 60.1% to 93.5% (Venman) and from 55.0% to 61.7%
  (DigiForests). TreeLoc++ 5,290 -> 5,313 found, 258 wrong stays, R100 92.7% -> 93.1%. Ours: 5,583 of 5,583 planar
  found (Venman), 786-793 (DigiForests), R100 at least 99.7% and 74.0%. Ours stays ahead of every forest row.

**Scope.** Evaluation only: no method is run, answers, thresholds and decisions are the stored ones; only the scoring
changes. The truth is read by the evaluator only. Code: [classes_and_scoring.py](../../scripts/proof/classes_and_scoring.py)
(it uses the loaders of [truth_score.py](../../scripts/proof/truth_score.py) and the MapClosures reader of
`scripts/mapclosures/eval_mc.py`). Row cache: `data/work/demos/proof/classes_rows/`.

## 1. Terms

- **Answer**: the pose a method gives at its stored setting. **te**: distance between answer and truth position (3-D).
  **re**: full 3-D angle between answer and truth rotation.
- **(i) Paper's classes**: found = te <= 2 m and re <= 5 deg; wrong = te > 15 m; near = every other answer. False =
  wrong + control answers.
- **(ii) Near counted as false**: found as in (i); False = near + wrong + control answers (= every answer that is not
  found, plus control answers). This is the "False with near" column of paper_tables.md.
- **(iii) Moved line**: found as in (i); wrong = te > 10 m, or te > 30 m; near = the rest.
- **Planar scoring** (the "planar" reading of `eval_mc.planar`, docs/baseline_mapclosures.md 2, the only definition
  in the documents for the car sets): the answer E in the frame of the truth G of the query, dl = G^-1 E; horizontal
  error = |(dl_x, dl_y)|; yaw error = |atan2(dl_10, dl_00)|. Found = horizontal error <= 2 m and yaw error <= 5 deg;
  wrong = horizontal error > 15 m; near = the rest. Height, roll and pitch are ignored. Forests: the stored `txy` and
  `yaw` of the per-query files (docs/baseline_forest_retrain.md 8a).
- **Error bands**: te in 0-2, 2-5, 5-15, 15-30, above 30 m. The column "0-2 over 5 deg" is the part of the 0-2 band
  with re > 5 deg (near under (i)).
- **Stored truth**: the truth of every stored table. **Corrected truth**: docs/proof/truth_corrected.md (DCC02,
  Riverside02, Sejong02; queries without a corrected truth keep the stored truth).
- **Rows**: ours single scan and accumulation, each with two tests (S >= 3, G >= 3) and with the third test F
  (same estimate, F only refuses); every baseline of paper_tables.md (STD on Sejong: map in 5 shards); MapClosures
  native and same data at rule B (docs/baseline_mapclosures.md 4). Accumulation with repair A
  (final_design_f.md 8) is not scored: its rows store no estimate.
- **Key rows** of a set: ours single scan and accumulation (two tests) and the three baselines with the most found
  answers on that set under the stored truth.
- **Order change**: two rows strictly ordered one way under (i) and strictly the other way under the other
  definition. Ties do not count. Rows of ours against each other do not count.

## 2. Method

- Rows: `data/work/demos/paper_tables/rows/<set>_<method>.parquet` (two-test rows and baselines),
  `data/work/demos/final_f/rows/<set>_ours_uf3|ufa3.parquet` (decision with F; estimate of the two-test row, te
  checked equal), STD on Sejong by `rows.load` with threshold 0.8289, MapClosures by `eval_mc.frame_at(set, m, 'B')`.
  Own queries and control queries are kept; every answer to a control query is false under every definition.
- Truth poses: `data.dataset(...).poses(seq)` (KITTI: SemanticKITTI poses), as the stored tables. For every answered
  own query te and re are computed again from the stored estimate and the truth, then the planar errors.
- Corrected truth: the files of truth_corrected.md (status ok); te, re and the planar errors are computed against
  them; the other queries keep the stored truth.

## 3. Check

- Stored counts reproduced on all 102 rows (17 rows x 6 sets): found / near / wrong and control answers equal to
  `paper_tables/tables.json` (two-test rows, baselines), `final_f/tables/car.json` (rows with F),
  paper_tables.md (STD on Sejong: 967 / 468 / 292) and baseline_mapclosures.md 4 (MapClosures, rule B). 0 differences.
- te and re computed again from the stored estimate and the truth poses: largest difference to the stored te and
  re 0 m and 0 deg on every answered own query of every row; no answered own query lacks an estimate.
- Planar reading of MapClosures (baseline_mapclosures.md 4, rows "B, planar"): 12 of 12 cells equal.
- Corrected truth: ours single scan 6,157 (across sessions) and 11,369 (Sejong02), BEVPlace++ 5,261 and 11,300,
  ImLPR wrong 190 on Sejong02: equal to truth_corrected.md.
- Forests: the 3-D rows equal paper_tables.md 8 (ours 5,567 / 16 / 0 and 784 / 9 / 0; BEVPlace++, Scan Context,
  TreeLoc++); R100 on x, y and yaw of the three BEVPlace++ rows equal baseline_forest_retrain.md 8a (93.5 / 87.1 /
  20.2 and 61.7 / 52.0 / 32.3).
- Full check table: `data/work/demos/proof/classes_scoring.md` section "Check".

## 4. Limits

- Ours in the forests: the per-query files store the horizontal error but not the yaw error. The planar found count
  is given as a range: lower bound = answers within 2 m horizontal and 5 deg in 3-D (the yaw error is at most the
  3-D angle); upper bound adds the answers within 2 m horizontal with more than 5 deg (DigiForests 7, Venman 0).
- The forest planar rows use the threshold of the 3-D row (same answers). baseline_forest_retrain.md 8a also gives
  BEVPlace++ rows at a threshold chosen with the planar check (Venman 1,218 / 0 / 0); R100 does not depend on the
  threshold.
- Accumulation with repair A is not scored (no estimate stored). Its counts under (i) are in final_design_f.md 8.
- Planar scoring is applied to every method, also to ours and the 6-DoF baselines; it is not a statement that a
  method estimates only x, y and yaw.
- The flat sum over the six sets mixes query counts; STD and BTC answer 1,713 key-frame queries of KITTI loop closure.
- The order of found answers between the stored and the corrected truth is in truth_corrected.md (not repeated).

## 5. Tables

Written by `classes_and_scoring.py` (data/work/demos/proof/classes_scoring.md, without the check table).

### Key rows per set: near counted as false and planar scoring

False (i) = wrong + control answers; False (ii) = near + wrong + control answers. Planar: x, y, yaw.

| Set | Truth | Row | Found | False (i) | False (ii) | Planar found | Planar False (i) | Planar False (ii) |
|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | stored | Ours, single scan, two tests | 2,466 | 0 | 0 | 2,466 | 0 | 0 |
| KITTI global localisation | stored | Ours, single scan, with F | 2,465 | 0 | 0 | 2,465 | 0 | 0 |
| KITTI global localisation | stored | Ours, accumulation, two tests | 2,709 | 0 | 14 | 2,710 | 0 | 13 |
| KITTI global localisation | stored | Ours, accumulation, with F | 2,708 | 0 | 13 | 2,709 | 0 | 12 |
| KITTI global localisation | stored | BEVPlace++ | 2,102 | 0 | 13 | 2,105 | 0 | 10 |
| KITTI global localisation | stored | EgoNN | 1,831 | 18 | 32 | 1,837 | 18 | 26 |
| KITTI global localisation | stored | MapClosures, same data | 1,785 | 0 | 5 | 1,785 | 0 | 5 |
| KITTI loop closure | stored | Ours, single scan, two tests | 2,958 | 0 | 0 | 2,958 | 0 | 0 |
| KITTI loop closure | stored | Ours, single scan, with F | 2,956 | 0 | 0 | 2,956 | 0 | 0 |
| KITTI loop closure | stored | Ours, accumulation, two tests | 3,282 | 1 | 16 | 3,283 | 1 | 15 |
| KITTI loop closure | stored | Ours, accumulation, with F | 3,282 | 0 | 15 | 3,283 | 0 | 14 |
| KITTI loop closure | stored | MapClosures native | 2,439 | 1 | 12 | 2,442 | 1 | 9 |
| KITTI loop closure | stored | BEVPlace++ | 2,242 | 2 | 18 | 2,248 | 2 | 12 |
| KITTI loop closure | stored | EgoNN | 1,755 | 20 | 35 | 1,762 | 20 | 28 |
| MulRan loop closure | stored | Ours, single scan, two tests | 9,890 | 1 | 28 | 9,891 | 1 | 27 |
| MulRan loop closure | stored | Ours, single scan, with F | 9,882 | 1 | 28 | 9,883 | 1 | 27 |
| MulRan loop closure | stored | Ours, accumulation, two tests | 10,057 | 0 | 121 | 10,059 | 0 | 119 |
| MulRan loop closure | stored | Ours, accumulation, with F | 10,035 | 0 | 121 | 10,037 | 0 | 119 |
| MulRan loop closure | stored | MapClosures native | 9,171 | 0 | 385 | 9,177 | 0 | 379 |
| MulRan loop closure | stored | MapClosures, same data | 7,654 | 2 | 387 | 7,872 | 2 | 169 |
| MulRan loop closure | stored | EgoNN | 6,973 | 0 | 0 | 6,973 | 0 | 0 |
| MulRan across sessions | stored | Ours, single scan, two tests | 2,886 | 0 | 3,422 | 2,890 | 0 | 3,418 |
| MulRan across sessions | stored | Ours, single scan, with F | 2,881 | 0 | 3,408 | 2,885 | 0 | 3,404 |
| MulRan across sessions | stored | Ours, accumulation, two tests | 2,861 | 0 | 3,488 | 2,881 | 0 | 3,468 |
| MulRan across sessions | stored | Ours, accumulation, with F | 2,848 | 0 | 3,480 | 2,868 | 0 | 3,460 |
| MulRan across sessions | stored | BEVPlace++ | 2,823 | 47 | 2,633 | 2,831 | 47 | 2,625 |
| MulRan across sessions | stored | MapClosures native | 2,747 | 0 | 3,653 | 2,761 | 0 | 3,639 |
| MulRan across sessions | stored | MapClosures, same data | 2,559 | 1 | 2,614 | 2,587 | 1 | 2,586 |
| MulRan across sessions | corrected | Ours, single scan, two tests | 6,157 | 0 | 151 | 6,157 | 0 | 151 |
| MulRan across sessions | corrected | Ours, single scan, with F | 6,138 | 0 | 151 | 6,138 | 0 | 151 |
| MulRan across sessions | corrected | Ours, accumulation, two tests | 6,164 | 0 | 185 | 6,165 | 0 | 184 |
| MulRan across sessions | corrected | Ours, accumulation, with F | 6,143 | 0 | 185 | 6,144 | 0 | 184 |
| MulRan across sessions | corrected | BEVPlace++ | 5,261 | 47 | 195 | 5,261 | 47 | 195 |
| MulRan across sessions | corrected | MapClosures native | 6,028 | 0 | 372 | 6,033 | 0 | 367 |
| MulRan across sessions | corrected | MapClosures, same data | 4,807 | 1 | 366 | 5,004 | 1 | 169 |
| NCLT | stored | Ours, single scan, two tests | 20,858 | 0 | 268 | 21,014 | 0 | 112 |
| NCLT | stored | Ours, single scan, with F | 20,383 | 0 | 250 | 20,532 | 0 | 101 |
| NCLT | stored | Ours, accumulation, two tests | 22,105 | 0 | 1,567 | 23,137 | 0 | 535 |
| NCLT | stored | Ours, accumulation, with F | 21,814 | 0 | 1,526 | 22,814 | 0 | 526 |
| NCLT | stored | BEVPlace++ | 19,872 | 9 | 364 | 19,966 | 9 | 270 |
| NCLT | stored | UniLGL, 10 scans | 9,002 | 9 | 819 | 9,099 | 9 | 722 |
| NCLT | stored | UniLGL | 7,692 | 26 | 1,016 | 7,874 | 25 | 834 |
| MulRan Sejong | stored | Ours, single scan, two tests | 9,579 | 0 | 1,942 | 9,598 | 0 | 1,923 |
| MulRan Sejong | stored | Ours, single scan, with F | 9,555 | 0 | 1,934 | 9,573 | 0 | 1,916 |
| MulRan Sejong | stored | Ours, accumulation, two tests | 10,413 | 0 | 2,107 | 10,429 | 0 | 2,091 |
| MulRan Sejong | stored | Ours, accumulation, with F | 10,402 | 0 | 2,103 | 10,418 | 0 | 2,087 |
| MulRan Sejong | stored | BEVPlace++ | 9,561 | 464 | 2,588 | 9,570 | 464 | 2,579 |
| MulRan Sejong | stored | Scan Context | 7,085 | 157 | 1,695 | 7,092 | 157 | 1,688 |
| MulRan Sejong | stored | ImLPR | 6,471 | 189 | 2,044 | 6,473 | 189 | 2,042 |
| MulRan Sejong | corrected | Ours, single scan, two tests | 11,369 | 0 | 152 | 11,369 | 0 | 152 |
| MulRan Sejong | corrected | Ours, single scan, with F | 11,337 | 0 | 152 | 11,337 | 0 | 152 |
| MulRan Sejong | corrected | Ours, accumulation, two tests | 12,345 | 0 | 175 | 12,347 | 0 | 173 |
| MulRan Sejong | corrected | Ours, accumulation, with F | 12,330 | 0 | 175 | 12,332 | 0 | 173 |
| MulRan Sejong | corrected | BEVPlace++ | 11,300 | 464 | 849 | 11,301 | 464 | 848 |
| MulRan Sejong | corrected | Scan Context | 8,413 | 157 | 367 | 8,413 | 157 | 367 |
| MulRan Sejong | corrected | ImLPR | 7,580 | 190 | 935 | 7,581 | 188 | 934 |

### Sums over the six car sets

Stored = stored truth on every set; corrected = corrected truth on MulRan across sessions and Sejong (queries with a corrected truth), stored truth elsewhere. False (ii) = near + wrong + control answers. STD and BTC: KITTI loop closure on 1,713 key-frame queries.

| Method | Truth | Found | Near | Wrong | Control | False (i) | False (ii) | Wrong at 10 m (+ control) | Wrong at 30 m (+ control) | Planar found / near / wrong | Planar False (ii) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | stored | 48,637 | 5,659 | 1 | 0 | 1 | 5,660 | 219 | 1 | 48,817 / 5,479 / 1 | 5,480 |
| Ours, single scan, two tests | corrected | 53,698 | 598 | 1 | 0 | 1 | 599 | 2 | 1 | 53,855 / 441 / 1 | 442 |
| Ours, single scan, with F | stored | 48,122 | 5,619 | 1 | 0 | 1 | 5,620 | 219 | 1 | 48,294 / 5,447 / 1 | 5,448 |
| Ours, single scan, with F | corrected | 53,161 | 580 | 1 | 0 | 1 | 581 | 2 | 1 | 53,311 / 430 / 1 | 431 |
| Ours, accumulation, two tests | stored | 51,427 | 7,312 | 1 | 0 | 1 | 7,313 | 212 | 1 | 52,499 / 6,240 / 1 | 6,241 |
| Ours, accumulation, two tests | corrected | 56,662 | 2,077 | 1 | 0 | 1 | 2,078 | 2 | 1 | 57,701 / 1,038 / 1 | 1,039 |
| Ours, accumulation, with F | stored | 51,089 | 7,258 | 0 | 0 | 0 | 7,258 | 211 | 0 | 52,129 / 6,218 / 0 | 6,218 |
| Ours, accumulation, with F | corrected | 56,312 | 2,035 | 0 | 0 | 0 | 2,035 | 1 | 0 | 57,319 / 1,028 / 0 | 1,028 |
| BEVPlace++ | stored | 43,563 | 5,098 | 522 | 0 | 522 | 5,620 | 719 | 415 | 43,684 / 4,977 / 522 | 5,499 |
| BEVPlace++ | corrected | 47,740 | 921 | 522 | 0 | 522 | 1,443 | 558 | 416 | 47,845 / 816 / 522 | 1,338 |
| EgoNN | stored | 18,368 | 1,407 | 44 | 0 | 44 | 1,451 | 48 | 42 | 18,421 / 1,354 / 44 | 1,398 |
| EgoNN | corrected | 19,542 | 233 | 44 | 0 | 44 | 277 | 48 | 42 | 19,590 / 185 / 44 | 229 |
| ImLPR | stored | 16,537 | 4,647 | 365 | 0 | 365 | 5,012 | 417 | 284 | 16,563 / 4,621 / 365 | 4,986 |
| ImLPR | corrected | 19,174 | 2,009 | 366 | 0 | 366 | 2,375 | 413 | 283 | 19,200 / 1,985 / 364 | 2,349 |
| UniLGL | stored | 15,627 | 3,478 | 123 | 4 | 127 | 3,605 | 171 | 84 | 15,819 / 3,287 / 122 | 3,413 |
| UniLGL | corrected | 17,641 | 1,466 | 121 | 4 | 125 | 1,591 | 166 | 83 | 17,829 / 1,279 / 120 | 1,403 |
| UniLGL, 10 scans | stored | 20,521 | 3,769 | 41 | 0 | 41 | 3,810 | 60 | 31 | 20,621 / 3,669 / 41 | 3,710 |
| UniLGL, 10 scans | corrected | 22,922 | 1,368 | 41 | 0 | 41 | 1,409 | 45 | 31 | 23,020 / 1,270 / 41 | 1,311 |
| Scan Context | stored | 15,253 | 3,476 | 307 | 0 | 307 | 3,783 | 319 | 274 | 15,264 / 3,465 / 307 | 3,772 |
| Scan Context | corrected | 18,270 | 459 | 307 | 0 | 307 | 766 | 318 | 273 | 18,272 / 457 / 307 | 764 |
| STD | stored | 2,525 | 534 | 373 | 9 | 382 | 916 | 422 | 321 | 2,528 / 531 / 373 | 913 |
| STD | corrected | 2,838 | 222 | 372 | 9 | 381 | 603 | 424 | 321 | 2,842 / 218 / 372 | 599 |
| BTC | stored | 3,499 | 992 | 67 | 3 | 70 | 1,062 | 71 | 59 | 3,503 / 989 / 66 | 1,058 |
| BTC | corrected | 4,405 | 86 | 67 | 3 | 70 | 156 | 71 | 58 | 4,408 / 84 / 66 | 153 |
| SegMap native | stored | 2,220 | 329 | 33 | 0 | 33 | 362 | 68 | 27 | 2,337 / 212 / 33 | 245 |
| SegMap native | corrected | 2,378 | 171 | 33 | 0 | 33 | 204 | 40 | 27 | 2,520 / 29 / 33 | 62 |
| SegMap, same data | stored | 4,644 | 258 | 81 | 0 | 81 | 339 | 86 | 60 | 4,770 / 132 / 81 | 213 |
| SegMap, same data | corrected | 4,735 | 167 | 81 | 0 | 81 | 248 | 83 | 59 | 4,874 / 28 / 81 | 109 |
| SegMap, 10 scans | stored | 953 | 219 | 11 | 1 | 12 | 231 | 19 | 7 | 992 / 181 / 10 | 192 |
| SegMap, 10 scans | corrected | 1,106 | 67 | 10 | 1 | 11 | 78 | 12 | 7 | 1,153 / 21 / 9 | 31 |
| MapClosures native | stored | 26,152 | 10,933 | 18 | 1 | 19 | 10,952 | 281 | 7 | 30,973 / 6,122 / 8 | 6,131 |
| MapClosures native | corrected | 30,303 | 6,782 | 18 | 1 | 19 | 6,801 | 82 | 7 | 35,111 / 1,984 / 8 | 1,993 |
| MapClosures, same data | stored | 18,472 | 5,884 | 4 | 0 | 4 | 5,888 | 160 | 3 | 21,092 / 3,264 / 4 | 3,268 |
| MapClosures, same data | corrected | 20,913 | 3,443 | 4 | 0 | 4 | 3,447 | 9 | 3 | 23,710 / 646 / 4 | 650 |

### Order changes between the definitions

A pair counts when the two rows are strictly ordered one way under the paper's classes (i) and strictly the other way under the other definition (ties do not count). Columns 5-6 count the changed pairs over all rows (ours against ours not counted). Column 7 names the changed pairs among the key rows (value under (i) -> value under the definition).

| Set | Truth | Measure | Definition | Changed pairs, ours against a baseline: ours now behind / now ahead | Changed pairs among baselines | Changed pairs among the key rows |
|---|---|---|---|---|---|---|
| KITTI global localisation | stored | found | planar | 0 / 0 | 0 | none |
| KITTI global localisation | stored | False | (ii) near false | 2 / 0 | 17 | none |
| KITTI global localisation | stored | False | (iii) 10 m | 0 / 0 | 2 | none |
| KITTI global localisation | stored | False | (iii) 30 m | 0 / 0 | 0 | none |
| KITTI global localisation | stored | False | planar | 0 / 0 | 0 | none |
| KITTI global localisation | stored | False | planar, near false | 2 / 0 | 16 | none |
| KITTI loop closure | stored | found | planar | 0 / 0 | 0 | none |
| KITTI loop closure | stored | False | (ii) near false | 7 / 1 | 19 | none |
| KITTI loop closure | stored | False | (iii) 10 m | 0 / 0 | 0 | none |
| KITTI loop closure | stored | False | (iii) 30 m | 0 / 0 | 0 | none |
| KITTI loop closure | stored | False | planar | 0 / 0 | 0 | none |
| KITTI loop closure | stored | False | planar, near false | 9 / 1 | 17 | Ours, accumulation, two tests 1 -> 15 against BEVPlace++ 2 -> 12 |
| MulRan loop closure | stored | found | planar | 0 / 0 | 0 | none |
| MulRan loop closure | stored | False | (ii) near false | 6 / 4 | 6 | Ours, single scan, two tests 1 -> 28 against MapClosures native 0 -> 385 |
| MulRan loop closure | stored | False | (iii) 10 m | 0 / 0 | 0 | none |
| MulRan loop closure | stored | False | (iii) 30 m | 0 / 0 | 0 | none |
| MulRan loop closure | stored | False | planar | 0 / 0 | 0 | none |
| MulRan loop closure | stored | False | planar, near false | 8 / 2 | 11 | Ours, single scan, two tests 1 -> 27 against MapClosures native 0 -> 379; MapClosures native 0 -> 379 against MapClosures, same data 2 -> 169 |
| MulRan across sessions | stored | found | planar | 0 / 0 | 0 | none |
| MulRan across sessions | stored | False | (ii) near false | 36 / 0 | 33 | Ours, single scan, two tests 0 -> 3,422 against BEVPlace++ 47 -> 2,633; Ours, single scan, two tests 0 -> 3,422 against MapClosures, same data 1 -> 2,614; Ours, accumulation, two tests 0 -> 3,488 against BEVPlace++ 47 -> 2,633; Ours, accumulation, two tests 0 -> 3,488 against MapClosures, same data 1 -> 2,614; BEVPlace++ 47 -> 2,633 against MapClosures native 0 -> 3,653; MapClosures native 0 -> 3,653 against MapClosures, same data 1 -> 2,614 |
| MulRan across sessions | stored | False | (iii) 10 m | 36 / 0 | 23 | Ours, single scan, two tests 0 -> 218 against BEVPlace++ 47 -> 209; Ours, single scan, two tests 0 -> 218 against MapClosures, same data 1 -> 152; Ours, accumulation, two tests 0 -> 211 against BEVPlace++ 47 -> 209; Ours, accumulation, two tests 0 -> 211 against MapClosures, same data 1 -> 152; BEVPlace++ 47 -> 209 against MapClosures native 0 -> 220; MapClosures native 0 -> 220 against MapClosures, same data 1 -> 152 |
| MulRan across sessions | stored | False | (iii) 30 m | 0 / 0 | 1 | none |
| MulRan across sessions | stored | False | planar | 0 / 0 | 0 | none |
| MulRan across sessions | stored | False | planar, near false | 36 / 0 | 30 | Ours, single scan, two tests 0 -> 3,418 against BEVPlace++ 47 -> 2,625; Ours, single scan, two tests 0 -> 3,418 against MapClosures, same data 1 -> 2,586; Ours, accumulation, two tests 0 -> 3,468 against BEVPlace++ 47 -> 2,625; Ours, accumulation, two tests 0 -> 3,468 against MapClosures, same data 1 -> 2,586; BEVPlace++ 47 -> 2,625 against MapClosures native 0 -> 3,639; MapClosures native 0 -> 3,639 against MapClosures, same data 1 -> 2,586 |
| MulRan across sessions | corrected | found | planar | 0 / 0 | 0 | none |
| MulRan across sessions | corrected | False | (ii) near false | 18 / 0 | 26 | BEVPlace++ 47 -> 195 against MapClosures native 0 -> 372; BEVPlace++ 47 -> 195 against MapClosures, same data 1 -> 366; MapClosures native 0 -> 372 against MapClosures, same data 1 -> 366 |
| MulRan across sessions | corrected | False | (iii) 10 m | 0 / 0 | 5 | MapClosures native 0 -> 21 against MapClosures, same data 1 -> 1 |
| MulRan across sessions | corrected | False | (iii) 30 m | 0 / 0 | 1 | none |
| MulRan across sessions | corrected | False | planar | 0 / 0 | 0 | none |
| MulRan across sessions | corrected | False | planar, near false | 20 / 0 | 20 | Ours, accumulation, two tests 0 -> 184 against MapClosures, same data 1 -> 169; BEVPlace++ 47 -> 195 against MapClosures native 0 -> 367; MapClosures native 0 -> 367 against MapClosures, same data 1 -> 169 |
| NCLT | stored | found | planar | 0 / 0 | 3 | none |
| NCLT | stored | False | (ii) near false | 12 / 0 | 7 | Ours, accumulation, two tests 0 -> 1,567 against BEVPlace++ 9 -> 364; Ours, accumulation, two tests 0 -> 1,567 against UniLGL 26 -> 1,016; Ours, accumulation, two tests 0 -> 1,567 against UniLGL, 10 scans 9 -> 819 |
| NCLT | stored | False | (iii) 10 m | 0 / 0 | 2 | none |
| NCLT | stored | False | (iii) 30 m | 0 / 0 | 2 | none |
| NCLT | stored | False | planar | 0 / 0 | 2 | none |
| NCLT | stored | False | planar, near false | 10 / 0 | 4 | Ours, accumulation, two tests 0 -> 535 against BEVPlace++ 9 -> 270 |
| MulRan Sejong | stored | found | planar | 0 / 1 | 0 | none |
| MulRan Sejong | stored | False | (ii) near false | 38 / 0 | 19 | Ours, single scan, two tests 0 -> 1,942 against Scan Context 157 -> 1,695; Ours, accumulation, two tests 0 -> 2,107 against ImLPR 189 -> 2,044; Ours, accumulation, two tests 0 -> 2,107 against Scan Context 157 -> 1,695 |
| MulRan Sejong | stored | False | (iii) 10 m | 0 / 0 | 1 | none |
| MulRan Sejong | stored | False | (iii) 30 m | 0 / 0 | 1 | none |
| MulRan Sejong | stored | False | planar | 0 / 0 | 0 | none |
| MulRan Sejong | stored | False | planar, near false | 38 / 0 | 19 | Ours, single scan, two tests 0 -> 1,923 against Scan Context 157 -> 1,688; Ours, accumulation, two tests 0 -> 2,091 against ImLPR 189 -> 2,042; Ours, accumulation, two tests 0 -> 2,091 against Scan Context 157 -> 1,688 |
| MulRan Sejong | corrected | found | planar | 0 / 0 | 0 | none |
| MulRan Sejong | corrected | False | (ii) near false | 20 / 0 | 13 | BEVPlace++ 464 -> 849 against ImLPR 190 -> 935 |
| MulRan Sejong | corrected | False | (iii) 10 m | 0 / 0 | 1 | none |
| MulRan Sejong | corrected | False | (iii) 30 m | 0 / 0 | 1 | none |
| MulRan Sejong | corrected | False | planar | 0 / 0 | 0 | none |
| MulRan Sejong | corrected | False | planar, near false | 20 / 0 | 12 | BEVPlace++ 464 -> 848 against ImLPR 190 -> 934 |

### Forests: 3-D against x, y, yaw with the same answers

Found / near / wrong over all queries; R100 = recall at 100% precision by a full sweep of the score (right = found, false = wrong). The answers are those of the 3-D row (same threshold).

| Set | Row | Queries | 3-D | R100 3-D % | x, y, yaw | R100 x, y, yaw % |
|---|---|---|---|---|---|---|
| Wild-Places Venman | Ours, final design | 5,583 | 5,567 / 16 / 0 | 99.7 | found 5,583 of 5,583 answers, wrong 0 | at least 99.7 (yaw not stored) |
| Wild-Places Venman | BEVPlace++, retrained on other forest places | 5,583 | 311 / 17 / 0 | 60.1 | 328 / 0 / 0 | 93.5 |
| Wild-Places Venman | BEVPlace++, trained on the map session | 5,583 | 100 / 0 / 0 | 56.2 | 100 / 0 / 0 | 87.1 |
| Wild-Places Venman | BEVPlace++, public KITTI weights | 5,583 | 41 / 0 / 0 | 14.4 | 41 / 0 / 0 | 20.2 |
| Wild-Places Venman | Scan Context | 5,583 | 80 / 19 / 25 | 0.3 | 89 / 10 / 25 | 0.3 |
| Wild-Places Venman | TreeLoc++ first answer | 5,583 | 5,290 / 35 / 258 | 92.7 | 5,313 / 12 / 258 | 93.1 |
| DigiForests | Ours, final design | 1,441 | 784 / 9 / 0 | 74.0 | found 786 to 793 of 793 answers, wrong 0 | at least 74.0 (yaw not stored) |
| DigiForests | BEVPlace++, retrained on other forest places | 1,441 | 315 / 28 / 0 | 55.0 | 343 / 0 / 0 | 61.7 |
| DigiForests | BEVPlace++, trained on the map session | 1,441 | 248 / 26 / 0 | 45.7 | 274 / 0 / 0 | 52.0 |
| DigiForests | BEVPlace++, public KITTI weights | 1,441 | 227 / 26 / 0 | 27.6 | 253 / 0 / 0 | 32.3 |
| DigiForests | Scan Context | 1,441 | 2 / 0 / 0 | 1.0 | 2 / 0 / 0 | 1.1 |

### Per set: error bands and every row under every definition

#### KITTI global localisation, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 2,466 | 2,466 | 0 | 0 | 0 | 0 | 0 | 0 of 7,135 |
| Ours, single scan, with F | 2,465 | 2,465 | 0 | 0 | 0 | 0 | 0 | 0 of 7,135 |
| Ours, accumulation, two tests | 2,723 | 2,719 | 4 | 0 | 0 | 0 | 10 | 0 of 7,135 |
| Ours, accumulation, with F | 2,721 | 2,718 | 3 | 0 | 0 | 0 | 10 | 0 of 7,135 |
| BEVPlace++ | 2,115 | 2,102 | 13 | 0 | 0 | 0 | 0 | 0 of 7,135 |
| EgoNN | 1,863 | 1,831 | 14 | 0 | 0 | 18 | 0 | 0 of 7,135 |
| ImLPR | 1,561 | 1,493 | 13 | 0 | 0 | 55 | 126 | 0 of 7,135 |
| UniLGL | 1,233 | 1,175 | 52 | 5 | 0 | 1 | 0 | 0 of 7,135 |
| UniLGL, 10 scans | 1,614 | 1,520 | 84 | 8 | 0 | 2 | 0 | 0 of 7,135 |
| Scan Context | 1,376 | 1,343 | 30 | 3 | 0 | 0 | 0 | 0 of 7,135 |
| STD | 1,419 | 1,340 | 20 | 20 | 11 | 28 | 2 | 9 of 7,135 |
| BTC | 1,028 | 1,013 | 1 | 1 | 4 | 9 | 0 | 2 of 7,135 |
| SegMap native | 920 | 904 | 0 | 0 | 0 | 16 | 1 | 0 of 7,135 |
| SegMap, same data | 1,277 | 1,219 | 2 | 2 | 17 | 37 | 10 | 0 of 7,135 |
| SegMap, 10 scans | 390 | 387 | 3 | 0 | 0 | 0 | 5 | 0 of 7,135 |
| MapClosures native | 1,775 | 1,769 | 4 | 0 | 0 | 2 | 0 | 1 of 7,135 |
| MapClosures, same data | 1,790 | 1,785 | 5 | 0 | 0 | 0 | 0 | 0 of 7,135 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 2,466 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 2,466 / 0 / 0 | 0 | 0 |
| Ours, single scan, with F | 2,465 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 2,465 / 0 / 0 | 0 | 0 |
| Ours, accumulation, two tests | 2,709 | 14 / 0 | 0 | 14 | 14 / 0, 0 | 14 / 0, 0 | 2,710 / 13 / 0 | 0 | 13 |
| Ours, accumulation, with F | 2,708 | 13 / 0 | 0 | 13 | 13 / 0, 0 | 13 / 0, 0 | 2,709 / 12 / 0 | 0 | 12 |
| BEVPlace++ | 2,102 | 13 / 0 | 0 | 13 | 13 / 0, 0 | 13 / 0, 0 | 2,105 / 10 / 0 | 0 | 10 |
| EgoNN | 1,831 | 14 / 18 | 18 | 32 | 14 / 18, 18 | 14 / 18, 18 | 1,837 / 8 / 18 | 18 | 26 |
| ImLPR | 1,367 | 139 / 55 | 55 | 194 | 139 / 55, 55 | 139 / 55, 55 | 1,369 / 137 / 55 | 55 | 192 |
| UniLGL | 1,175 | 57 / 1 | 1 | 58 | 57 / 1, 1 | 57 / 1, 1 | 1,178 / 54 / 1 | 1 | 55 |
| UniLGL, 10 scans | 1,520 | 92 / 2 | 2 | 94 | 92 / 2, 2 | 92 / 2, 2 | 1,520 / 92 / 2 | 2 | 94 |
| Scan Context | 1,343 | 33 / 0 | 0 | 33 | 32 / 1, 1 | 33 / 0, 0 | 1,344 / 32 / 0 | 0 | 32 |
| STD | 1,338 | 42 / 39 | 48 | 90 | 34 / 47, 56 | 53 / 28, 37 | 1,339 / 41 / 39 | 48 | 89 |
| BTC | 1,013 | 2 / 13 | 15 | 17 | 1 / 14, 16 | 6 / 9, 11 | 1,013 / 2 / 13 | 15 | 17 |
| SegMap native | 903 | 1 / 16 | 16 | 17 | 1 / 16, 16 | 1 / 16, 16 | 903 / 1 / 16 | 16 | 17 |
| SegMap, same data | 1,209 | 14 / 54 | 54 | 68 | 13 / 55, 55 | 31 / 37, 37 | 1,219 / 4 / 54 | 54 | 58 |
| SegMap, 10 scans | 382 | 8 / 0 | 0 | 8 | 8 / 0, 0 | 8 / 0, 0 | 390 / 0 / 0 | 0 | 0 |
| MapClosures native | 1,769 | 4 / 2 | 3 | 7 | 4 / 2, 3 | 4 / 2, 3 | 1,771 / 2 / 2 | 3 | 5 |
| MapClosures, same data | 1,785 | 5 / 0 | 0 | 5 | 5 / 0, 0 | 5 / 0, 0 | 1,785 / 5 / 0 | 0 | 5 |

#### KITTI loop closure, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 2,958 | 2,958 | 0 | 0 | 0 | 0 | 0 | 0 of 1,718 |
| Ours, single scan, with F | 2,956 | 2,956 | 0 | 0 | 0 | 0 | 0 | 0 of 1,718 |
| Ours, accumulation, two tests | 3,298 | 3,294 | 3 | 0 | 0 | 1 | 12 | 0 of 1,718 |
| Ours, accumulation, with F | 3,297 | 3,294 | 3 | 0 | 0 | 0 | 12 | 0 of 1,718 |
| BEVPlace++ | 2,260 | 2,245 | 13 | 0 | 0 | 2 | 3 | 0 of 1,718 |
| EgoNN | 1,790 | 1,756 | 14 | 0 | 0 | 20 | 1 | 0 of 1,718 |
| ImLPR | 1,622 | 1,556 | 10 | 0 | 0 | 56 | 136 | 0 of 1,718 |
| UniLGL | 1,056 | 1,020 | 35 | 1 | 0 | 0 | 0 | 0 of 1,718 |
| UniLGL, 10 scans | 1,533 | 1,457 | 67 | 2 | 0 | 7 | 0 | 0 of 1,718 |
| Scan Context | 1,426 | 1,380 | 30 | 3 | 0 | 13 | 0 | 0 of 1,718 |
| STD | 137 | 112 | 1 | 3 | 1 | 20 | 0 | 0 of 1,713 |
| BTC | 108 | 96 | 1 | 0 | 3 | 8 | 1 | 1 of 1,713 |
| SegMap native | 186 | 186 | 0 | 0 | 0 | 0 | 0 | 0 of 1,718 |
| SegMap, same data | 533 | 523 | 0 | 0 | 2 | 8 | 1 | 0 of 1,718 |
| SegMap, 10 scans | 100 | 98 | 0 | 0 | 0 | 2 | 0 | 0 of 1,718 |
| MapClosures native | 2,451 | 2,440 | 10 | 0 | 0 | 1 | 1 | 0 of 1,718 |
| MapClosures, same data | 1,727 | 1,725 | 1 | 1 | 0 | 0 | 0 | 0 of 1,718 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 2,958 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 2,958 / 0 / 0 | 0 | 0 |
| Ours, single scan, with F | 2,956 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 2,956 / 0 / 0 | 0 | 0 |
| Ours, accumulation, two tests | 3,282 | 15 / 1 | 1 | 16 | 15 / 1, 1 | 15 / 1, 1 | 3,283 / 14 / 1 | 1 | 15 |
| Ours, accumulation, with F | 3,282 | 15 / 0 | 0 | 15 | 15 / 0, 0 | 15 / 0, 0 | 3,283 / 14 / 0 | 0 | 14 |
| BEVPlace++ | 2,242 | 16 / 2 | 2 | 18 | 16 / 2, 2 | 16 / 2, 2 | 2,248 / 10 / 2 | 2 | 12 |
| EgoNN | 1,755 | 15 / 20 | 20 | 35 | 15 / 20, 20 | 15 / 20, 20 | 1,762 / 8 / 20 | 20 | 28 |
| ImLPR | 1,420 | 146 / 56 | 56 | 202 | 146 / 56, 56 | 146 / 56, 56 | 1,422 / 144 / 56 | 56 | 200 |
| UniLGL | 1,020 | 36 / 0 | 0 | 36 | 36 / 0, 0 | 36 / 0, 0 | 1,023 / 33 / 0 | 0 | 33 |
| UniLGL, 10 scans | 1,457 | 69 / 7 | 7 | 76 | 69 / 7, 7 | 69 / 7, 7 | 1,457 / 69 / 7 | 7 | 76 |
| Scan Context | 1,380 | 33 / 13 | 13 | 46 | 32 / 14, 14 | 33 / 13, 13 | 1,381 / 32 / 13 | 13 | 45 |
| STD | 112 | 4 / 21 | 21 | 25 | 3 / 22, 22 | 5 / 20, 20 | 112 / 4 / 21 | 21 | 25 |
| BTC | 95 | 2 / 11 | 12 | 14 | 2 / 11, 12 | 5 / 8, 9 | 97 / 1 / 10 | 11 | 12 |
| SegMap native | 186 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 186 / 0 / 0 | 0 | 0 |
| SegMap, same data | 522 | 1 / 10 | 10 | 11 | 1 / 10, 10 | 3 / 8, 8 | 523 / 0 / 10 | 10 | 10 |
| SegMap, 10 scans | 98 | 0 / 2 | 2 | 2 | 0 / 2, 2 | 0 / 2, 2 | 98 / 0 / 2 | 2 | 2 |
| MapClosures native | 2,439 | 11 / 1 | 1 | 12 | 11 / 1, 1 | 11 / 1, 1 | 2,442 / 8 / 1 | 1 | 9 |
| MapClosures, same data | 1,725 | 2 / 0 | 0 | 2 | 2 / 0, 0 | 2 / 0, 0 | 1,725 / 2 / 0 | 0 | 2 |

#### MulRan loop closure, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 9,918 | 9,890 | 27 | 0 | 0 | 1 | 0 | 0 of 2,145 |
| Ours, single scan, with F | 9,910 | 9,882 | 27 | 0 | 0 | 1 | 0 | 0 of 2,145 |
| Ours, accumulation, two tests | 10,178 | 10,057 | 121 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| Ours, accumulation, with F | 10,156 | 10,035 | 121 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| BEVPlace++ | 6,967 | 6,963 | 4 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| EgoNN | 6,973 | 6,973 | 0 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| ImLPR | 4,931 | 4,926 | 5 | 0 | 0 | 0 | 18 | 0 of 2,145 |
| UniLGL | 3,281 | 3,278 | 3 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| UniLGL, 10 scans | 5,432 | 5,410 | 22 | 0 | 0 | 0 | 1 | 0 of 2,145 |
| Scan Context | 3,991 | 3,988 | 3 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| STD | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| BTC | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 of 2,145 |
| SegMap native | 1,048 | 1,021 | 26 | 1 | 0 | 0 | 28 | 0 of 2,145 |
| SegMap, same data | 2,960 | 2,906 | 45 | 2 | 1 | 6 | 60 | 0 of 2,145 |
| SegMap, 10 scans | 432 | 425 | 5 | 0 | 0 | 2 | 15 | 0 of 2,145 |
| MapClosures native | 9,556 | 9,172 | 358 | 26 | 0 | 0 | 1 | 0 of 2,145 |
| MapClosures, same data | 8,041 | 7,768 | 255 | 16 | 0 | 2 | 114 | 0 of 2,145 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 9,890 | 27 / 1 | 1 | 28 | 27 / 1, 1 | 27 / 1, 1 | 9,891 / 26 / 1 | 1 | 27 |
| Ours, single scan, with F | 9,882 | 27 / 1 | 1 | 28 | 27 / 1, 1 | 27 / 1, 1 | 9,883 / 26 / 1 | 1 | 27 |
| Ours, accumulation, two tests | 10,057 | 121 / 0 | 0 | 121 | 121 / 0, 0 | 121 / 0, 0 | 10,059 / 119 / 0 | 0 | 119 |
| Ours, accumulation, with F | 10,035 | 121 / 0 | 0 | 121 | 121 / 0, 0 | 121 / 0, 0 | 10,037 / 119 / 0 | 0 | 119 |
| BEVPlace++ | 6,963 | 4 / 0 | 0 | 4 | 4 / 0, 0 | 4 / 0, 0 | 6,964 / 3 / 0 | 0 | 3 |
| EgoNN | 6,973 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 6,973 / 0 / 0 | 0 | 0 |
| ImLPR | 4,908 | 23 / 0 | 0 | 23 | 23 / 0, 0 | 23 / 0, 0 | 4,910 / 21 / 0 | 0 | 21 |
| UniLGL | 3,278 | 3 / 0 | 0 | 3 | 3 / 0, 0 | 3 / 0, 0 | 3,278 / 3 / 0 | 0 | 3 |
| UniLGL, 10 scans | 5,409 | 23 / 0 | 0 | 23 | 23 / 0, 0 | 23 / 0, 0 | 5,409 / 23 / 0 | 0 | 23 |
| Scan Context | 3,988 | 3 / 0 | 0 | 3 | 3 / 0, 0 | 3 / 0, 0 | 3,988 / 3 / 0 | 0 | 3 |
| STD | 3 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 3 / 0 / 0 | 0 | 0 |
| BTC | 32 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 32 / 0 / 0 | 0 | 0 |
| SegMap native | 993 | 55 / 0 | 0 | 55 | 55 / 0, 0 | 55 / 0, 0 | 1,048 / 0 / 0 | 0 | 0 |
| SegMap, same data | 2,846 | 107 / 7 | 7 | 114 | 106 / 8, 8 | 108 / 6, 6 | 2,944 / 9 / 7 | 7 | 16 |
| SegMap, 10 scans | 410 | 20 / 2 | 2 | 22 | 20 / 2, 2 | 20 / 2, 2 | 430 / 0 / 2 | 2 | 2 |
| MapClosures native | 9,171 | 385 / 0 | 0 | 385 | 385 / 0, 0 | 385 / 0, 0 | 9,177 / 379 / 0 | 0 | 379 |
| MapClosures, same data | 7,654 | 385 / 2 | 2 | 387 | 385 / 2, 2 | 385 / 2, 2 | 7,872 / 167 / 2 | 2 | 169 |

#### MulRan across sessions, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 6,308 | 2,886 | 2,004 | 1,418 | 0 | 0 | 0 | 0 of 815 |
| Ours, single scan, with F | 6,289 | 2,881 | 1,993 | 1,415 | 0 | 0 | 0 | 0 of 815 |
| Ours, accumulation, two tests | 6,349 | 2,861 | 1,972 | 1,516 | 0 | 0 | 0 | 0 of 815 |
| Ours, accumulation, with F | 6,328 | 2,848 | 1,965 | 1,515 | 0 | 0 | 0 | 0 of 815 |
| BEVPlace++ | 5,456 | 2,823 | 1,542 | 1,044 | 13 | 34 | 0 | 0 of 815 |
| EgoNN | 1,237 | 593 | 556 | 88 | 0 | 0 | 0 | 0 of 815 |
| ImLPR | 3,513 | 1,473 | 1,509 | 471 | 37 | 23 | 15 | 0 of 815 |
| UniLGL | 2,409 | 962 | 1,115 | 331 | 0 | 1 | 0 | 0 of 815 |
| UniLGL, 10 scans | 2,896 | 1,238 | 1,225 | 430 | 1 | 2 | 0 | 0 of 815 |
| Scan Context | 3,463 | 1,458 | 1,361 | 507 | 21 | 116 | 1 | 0 of 815 |
| STD | 80 | 41 | 15 | 3 | 1 | 20 | 0 | 0 of 815 |
| BTC | 376 | 202 | 161 | 1 | 2 | 10 | 0 | 0 of 815 |
| SegMap native | 271 | 87 | 110 | 74 | 0 | 0 | 3 | 0 of 815 |
| SegMap, same data | 114 | 19 | 50 | 45 | 0 | 0 | 0 | 0 of 815 |
| SegMap, 10 scans | 226 | 50 | 91 | 83 | 1 | 1 | 1 | 0 of 815 |
| MapClosures native | 6,400 | 2,748 | 2,139 | 1,513 | 0 | 0 | 1 | 0 of 815 |
| MapClosures, same data | 5,173 | 2,563 | 1,641 | 968 | 0 | 1 | 4 | 0 of 815 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 2,886 | 3,422 / 0 | 0 | 3,422 | 3,204 / 218, 218 | 3,422 / 0, 0 | 2,890 / 3,418 / 0 | 0 | 3,418 |
| Ours, single scan, with F | 2,881 | 3,408 / 0 | 0 | 3,408 | 3,190 / 218, 218 | 3,408 / 0, 0 | 2,885 / 3,404 / 0 | 0 | 3,404 |
| Ours, accumulation, two tests | 2,861 | 3,488 / 0 | 0 | 3,488 | 3,277 / 211, 211 | 3,488 / 0, 0 | 2,881 / 3,468 / 0 | 0 | 3,468 |
| Ours, accumulation, with F | 2,848 | 3,480 / 0 | 0 | 3,480 | 3,269 / 211, 211 | 3,480 / 0, 0 | 2,868 / 3,460 / 0 | 0 | 3,460 |
| BEVPlace++ | 2,823 | 2,586 / 47 | 47 | 2,633 | 2,424 / 209, 209 | 2,599 / 34, 34 | 2,831 / 2,578 / 47 | 47 | 2,625 |
| EgoNN | 593 | 644 / 0 | 0 | 644 | 644 / 0, 0 | 644 / 0, 0 | 598 / 639 / 0 | 0 | 639 |
| ImLPR | 1,458 | 1,995 / 60 | 60 | 2,055 | 1,984 / 71, 71 | 2,032 / 23, 23 | 1,462 / 1,991 / 60 | 60 | 2,051 |
| UniLGL | 962 | 1,446 / 1 | 1 | 1,447 | 1,441 / 6, 6 | 1,446 / 1, 1 | 966 / 1,442 / 1 | 1 | 1,443 |
| UniLGL, 10 scans | 1,238 | 1,655 / 3 | 3 | 1,658 | 1,640 / 18, 18 | 1,656 / 2, 2 | 1,241 / 1,652 / 3 | 3 | 1,655 |
| Scan Context | 1,457 | 1,869 / 137 | 137 | 2,006 | 1,869 / 137, 137 | 1,890 / 116, 116 | 1,459 / 1,867 / 137 | 137 | 2,004 |
| STD | 41 | 18 / 21 | 21 | 39 | 16 / 23, 23 | 19 / 20, 20 | 41 / 18 / 21 | 21 | 39 |
| BTC | 202 | 162 / 12 | 12 | 174 | 162 / 12, 12 | 164 / 10, 10 | 202 / 162 / 12 | 12 | 174 |
| SegMap native | 84 | 187 / 0 | 0 | 187 | 159 / 28, 28 | 187 / 0, 0 | 104 / 167 / 0 | 0 | 167 |
| SegMap, same data | 19 | 95 / 0 | 0 | 95 | 92 / 3, 3 | 95 / 0, 0 | 24 / 90 / 0 | 0 | 90 |
| SegMap, 10 scans | 49 | 175 / 2 | 2 | 177 | 169 / 8, 8 | 176 / 1, 1 | 57 / 168 / 1 | 1 | 169 |
| MapClosures native | 2,747 | 3,653 / 0 | 0 | 3,653 | 3,433 / 220, 220 | 3,653 / 0, 0 | 2,761 / 3,639 / 0 | 0 | 3,639 |
| MapClosures, same data | 2,559 | 2,613 / 1 | 1 | 2,614 | 2,462 / 152, 152 | 2,613 / 1, 1 | 2,587 / 2,585 / 1 | 1 | 2,586 |

#### NCLT, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 21,126 | 21,101 | 25 | 0 | 0 | 0 | 243 | 0 of 2,799 |
| Ours, single scan, with F | 20,633 | 20,616 | 17 | 0 | 0 | 0 | 233 | 0 of 2,799 |
| Ours, accumulation, two tests | 23,672 | 23,353 | 298 | 21 | 0 | 0 | 1,248 | 0 of 2,799 |
| Ours, accumulation, with F | 23,340 | 23,031 | 288 | 21 | 0 | 0 | 1,217 | 0 of 2,799 |
| BEVPlace++ | 20,236 | 20,122 | 96 | 9 | 8 | 1 | 250 | 0 of 2,799 |
| EgoNN | 5,283 | 5,262 | 12 | 7 | 2 | 0 | 60 | 0 of 2,799 |
| ImLPR | 1,407 | 1,261 | 109 | 32 | 3 | 2 | 348 | 0 of 2,799 |
| UniLGL | 8,704 | 8,109 | 486 | 87 | 20 | 2 | 417 | 4 of 2,799 |
| UniLGL, 10 scans | 9,821 | 9,272 | 513 | 27 | 5 | 4 | 270 | 0 of 2,799 |
| Scan Context | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 of 2,799 |
| STD | 66 | 66 | 0 | 0 | 0 | 0 | 2 | 0 of 2,799 |
| BTC | 233 | 232 | 0 | 1 | 0 | 0 | 4 | 0 of 2,799 |
| SegMap native | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 of 2,799 |
| SegMap, same data | 27 | 25 | 1 | 1 | 0 | 0 | 10 | 0 of 2,799 |
| SegMap, 10 scans | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 of 2,799 |
| MapClosures native | 12,507 | 10,350 | 1,890 | 252 | 12 | 3 | 3,762 | 0 of 2,799 |
| MapClosures, same data | 6,378 | 5,471 | 819 | 87 | 1 | 0 | 1,708 | 0 of 2,799 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 20,858 | 268 / 0 | 0 | 268 | 268 / 0, 0 | 268 / 0, 0 | 21,014 / 112 / 0 | 0 | 112 |
| Ours, single scan, with F | 20,383 | 250 / 0 | 0 | 250 | 250 / 0, 0 | 250 / 0, 0 | 20,532 / 101 / 0 | 0 | 101 |
| Ours, accumulation, two tests | 22,105 | 1,567 / 0 | 0 | 1,567 | 1,567 / 0, 0 | 1,567 / 0, 0 | 23,137 / 535 / 0 | 0 | 535 |
| Ours, accumulation, with F | 21,814 | 1,526 / 0 | 0 | 1,526 | 1,526 / 0, 0 | 1,526 / 0, 0 | 22,814 / 526 / 0 | 0 | 526 |
| BEVPlace++ | 19,872 | 355 / 9 | 9 | 364 | 354 / 10, 10 | 363 / 1, 1 | 19,966 / 261 / 9 | 9 | 270 |
| EgoNN | 5,202 | 79 / 2 | 2 | 81 | 75 / 6, 6 | 81 / 0, 0 | 5,237 / 44 / 2 | 2 | 46 |
| ImLPR | 913 | 489 / 5 | 5 | 494 | 482 / 12, 12 | 492 / 2, 2 | 927 / 475 / 5 | 5 | 480 |
| UniLGL | 7,692 | 990 / 22 | 26 | 1,016 | 962 / 50, 54 | 1,010 / 2, 6 | 7,874 / 809 / 21 | 25 | 834 |
| UniLGL, 10 scans | 9,002 | 810 / 9 | 9 | 819 | 807 / 12, 12 | 815 / 4, 4 | 9,099 / 713 / 9 | 9 | 722 |
| Scan Context | 0 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 0 / 0 / 0 | 0 | 0 |
| STD | 64 | 2 / 0 | 0 | 2 | 2 / 0, 0 | 2 / 0, 0 | 65 / 1 / 0 | 0 | 1 |
| BTC | 228 | 5 / 0 | 0 | 5 | 5 / 0, 0 | 5 / 0, 0 | 229 / 4 / 0 | 0 | 4 |
| SegMap native | 0 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 0 / 0 / 0 | 0 | 0 |
| SegMap, same data | 15 | 12 / 0 | 0 | 12 | 12 / 0, 0 | 12 / 0, 0 | 25 / 2 / 0 | 0 | 2 |
| SegMap, 10 scans | 0 | 0 / 0 | 0 | 0 | 0 / 0, 0 | 0 / 0, 0 | 0 / 0 / 0 | 0 | 0 |
| MapClosures native | 6,588 | 5,904 / 15 | 15 | 5,919 | 5,862 / 57, 57 | 5,916 / 3, 3 | 11,377 / 1,125 / 5 | 5 | 1,130 |
| MapClosures, same data | 3,763 | 2,614 / 1 | 1 | 2,615 | 2,609 / 6, 6 | 2,615 / 0, 0 | 6,098 / 279 / 1 | 1 | 280 |

#### MulRan Sejong, stored truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 11,521 | 9,579 | 1,099 | 843 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, single scan, with F | 11,489 | 9,555 | 1,098 | 836 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, accumulation, two tests | 12,520 | 10,413 | 1,253 | 854 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, accumulation, with F | 12,505 | 10,402 | 1,253 | 850 | 0 | 0 | 0 | 0 of 2,146 |
| BEVPlace++ | 12,149 | 9,561 | 1,067 | 1,057 | 86 | 378 | 0 | 0 of 2,146 |
| EgoNN | 2,673 | 2,014 | 282 | 373 | 0 | 4 | 0 | 0 of 2,146 |
| ImLPR | 8,515 | 6,478 | 991 | 857 | 41 | 148 | 7 | 0 of 2,146 |
| UniLGL | 2,545 | 1,502 | 426 | 518 | 23 | 76 | 2 | 0 of 2,146 |
| UniLGL, 10 scans | 3,035 | 1,896 | 555 | 564 | 4 | 16 | 1 | 0 of 2,146 |
| Scan Context | 8,780 | 7,085 | 642 | 896 | 12 | 145 | 0 | 0 of 2,146 |
| STD | 1,727 | 967 | 221 | 247 | 48 | 244 | 0 | 0 of 2,146 |
| BTC | 2,781 | 1,929 | 322 | 499 | 2 | 29 | 0 | 0 of 2,146 |
| SegMap native | 157 | 79 | 22 | 39 | 6 | 11 | 25 | 0 of 2,146 |
| SegMap, same data | 72 | 34 | 2 | 26 | 1 | 9 | 1 | 0 of 2,146 |
| SegMap, 10 scans | 35 | 16 | 2 | 12 | 4 | 1 | 2 | 1 of 2,146 |
| MapClosures native | 4,414 | 3,440 | 508 | 466 | 0 | 0 | 2 | 0 of 2,146 |
| MapClosures, same data | 1,251 | 1,016 | 123 | 112 | 0 | 0 | 30 | 0 of 2,146 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 9,579 | 1,942 / 0 | 0 | 1,942 | 1,942 / 0, 0 | 1,942 / 0, 0 | 9,598 / 1,923 / 0 | 0 | 1,923 |
| Ours, single scan, with F | 9,555 | 1,934 / 0 | 0 | 1,934 | 1,934 / 0, 0 | 1,934 / 0, 0 | 9,573 / 1,916 / 0 | 0 | 1,916 |
| Ours, accumulation, two tests | 10,413 | 2,107 / 0 | 0 | 2,107 | 2,107 / 0, 0 | 2,107 / 0, 0 | 10,429 / 2,091 / 0 | 0 | 2,091 |
| Ours, accumulation, with F | 10,402 | 2,103 / 0 | 0 | 2,103 | 2,103 / 0, 0 | 2,103 / 0, 0 | 10,418 / 2,087 / 0 | 0 | 2,087 |
| BEVPlace++ | 9,561 | 2,124 / 464 | 464 | 2,588 | 2,090 / 498, 498 | 2,210 / 378, 378 | 9,570 / 2,115 / 464 | 464 | 2,579 |
| EgoNN | 2,014 | 655 / 4 | 4 | 659 | 655 / 4, 4 | 655 / 4, 4 | 2,014 / 655 / 4 | 4 | 659 |
| ImLPR | 6,471 | 1,855 / 189 | 189 | 2,044 | 1,821 / 223, 223 | 1,896 / 148, 148 | 6,473 / 1,853 / 189 | 189 | 2,042 |
| UniLGL | 1,500 | 946 / 99 | 99 | 1,045 | 935 / 110, 110 | 969 / 76, 76 | 1,500 / 946 / 99 | 99 | 1,045 |
| UniLGL, 10 scans | 1,895 | 1,120 / 20 | 20 | 1,140 | 1,119 / 21, 21 | 1,124 / 16, 16 | 1,895 / 1,120 / 20 | 20 | 1,140 |
| Scan Context | 7,085 | 1,538 / 157 | 157 | 1,695 | 1,528 / 167, 167 | 1,550 / 145, 145 | 7,092 / 1,531 / 157 | 157 | 1,688 |
| STD | 967 | 468 / 292 | 292 | 760 | 439 / 321, 321 | 516 / 244, 244 | 968 / 467 / 292 | 292 | 759 |
| BTC | 1,929 | 821 / 31 | 31 | 852 | 821 / 31, 31 | 823 / 29, 29 | 1,930 / 820 / 31 | 31 | 851 |
| SegMap native | 54 | 86 / 17 | 17 | 103 | 79 / 24, 24 | 92 / 11, 11 | 96 / 44 / 17 | 17 | 61 |
| SegMap, same data | 33 | 29 / 10 | 10 | 39 | 29 / 10, 10 | 30 / 9, 9 | 35 / 27 / 10 | 10 | 37 |
| SegMap, 10 scans | 14 | 16 / 5 | 6 | 22 | 15 / 6, 7 | 20 / 1, 2 | 17 / 13 / 5 | 6 | 19 |
| MapClosures native | 3,438 | 976 / 0 | 0 | 976 | 976 / 0, 0 | 976 / 0, 0 | 3,445 / 969 / 0 | 0 | 969 |
| MapClosures, same data | 986 | 265 / 0 | 0 | 265 | 265 / 0, 0 | 265 / 0, 0 | 1,025 / 226 / 0 | 0 | 226 |

#### MulRan across sessions, corrected truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 6,308 | 6,157 | 24 | 127 | 0 | 0 | 0 | 0 of 815 |
| Ours, single scan, with F | 6,289 | 6,138 | 24 | 127 | 0 | 0 | 0 | 0 of 815 |
| Ours, accumulation, two tests | 6,349 | 6,164 | 35 | 150 | 0 | 0 | 0 | 0 of 815 |
| Ours, accumulation, with F | 6,328 | 6,143 | 35 | 150 | 0 | 0 | 0 | 0 of 815 |
| BEVPlace++ | 5,456 | 5,261 | 36 | 112 | 13 | 34 | 0 | 0 of 815 |
| EgoNN | 1,237 | 1,214 | 9 | 14 | 0 | 0 | 0 | 0 of 815 |
| ImLPR | 3,513 | 3,034 | 316 | 103 | 38 | 22 | 48 | 0 of 815 |
| UniLGL | 2,409 | 2,265 | 71 | 72 | 0 | 1 | 4 | 0 of 815 |
| UniLGL, 10 scans | 2,896 | 2,732 | 87 | 74 | 1 | 2 | 0 | 0 of 815 |
| Scan Context | 3,463 | 3,146 | 94 | 86 | 21 | 116 | 0 | 0 of 815 |
| STD | 80 | 54 | 2 | 3 | 1 | 20 | 0 | 0 of 815 |
| BTC | 376 | 360 | 4 | 0 | 3 | 9 | 0 | 0 of 815 |
| SegMap native | 271 | 235 | 33 | 3 | 0 | 0 | 6 | 0 of 815 |
| SegMap, same data | 114 | 103 | 5 | 6 | 0 | 0 | 4 | 0 of 815 |
| SegMap, 10 scans | 226 | 204 | 11 | 9 | 1 | 1 | 6 | 0 of 815 |
| MapClosures native | 6,400 | 6,028 | 226 | 146 | 0 | 0 | 0 | 0 of 815 |
| MapClosures, same data | 5,173 | 4,947 | 127 | 98 | 0 | 1 | 140 | 0 of 815 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 6,157 | 151 / 0 | 0 | 151 | 150 / 1, 1 | 151 / 0, 0 | 6,157 / 151 / 0 | 0 | 151 |
| Ours, single scan, with F | 6,138 | 151 / 0 | 0 | 151 | 150 / 1, 1 | 151 / 0, 0 | 6,138 / 151 / 0 | 0 | 151 |
| Ours, accumulation, two tests | 6,164 | 185 / 0 | 0 | 185 | 184 / 1, 1 | 185 / 0, 0 | 6,165 / 184 / 0 | 0 | 184 |
| Ours, accumulation, with F | 6,143 | 185 / 0 | 0 | 185 | 184 / 1, 1 | 185 / 0, 0 | 6,144 / 184 / 0 | 0 | 184 |
| BEVPlace++ | 5,261 | 148 / 47 | 47 | 195 | 145 / 50, 50 | 161 / 34, 34 | 5,261 / 148 / 47 | 47 | 195 |
| EgoNN | 1,214 | 23 / 0 | 0 | 23 | 23 / 0, 0 | 23 / 0, 0 | 1,214 / 23 / 0 | 0 | 23 |
| ImLPR | 2,986 | 467 / 60 | 60 | 527 | 456 / 71, 71 | 505 / 22, 22 | 2,991 / 462 / 60 | 60 | 522 |
| UniLGL | 2,261 | 147 / 1 | 1 | 148 | 147 / 1, 1 | 147 / 1, 1 | 2,261 / 147 / 1 | 1 | 148 |
| UniLGL, 10 scans | 2,732 | 161 / 3 | 3 | 164 | 161 / 3, 3 | 162 / 2, 2 | 2,733 / 160 / 3 | 3 | 163 |
| Scan Context | 3,146 | 180 / 137 | 137 | 317 | 180 / 137, 137 | 201 / 116, 116 | 3,146 / 180 / 137 | 137 | 317 |
| STD | 54 | 5 / 21 | 21 | 26 | 3 / 23, 23 | 6 / 20, 20 | 54 / 5 / 21 | 21 | 26 |
| BTC | 360 | 4 / 12 | 12 | 16 | 4 / 12, 12 | 7 / 9, 9 | 360 / 4 / 12 | 12 | 16 |
| SegMap native | 229 | 42 / 0 | 0 | 42 | 42 / 0, 0 | 42 / 0, 0 | 265 / 6 / 0 | 0 | 6 |
| SegMap, same data | 99 | 15 / 0 | 0 | 15 | 15 / 0, 0 | 15 / 0, 0 | 107 / 7 / 0 | 0 | 7 |
| SegMap, 10 scans | 198 | 26 / 2 | 2 | 28 | 26 / 2, 2 | 27 / 1, 1 | 212 / 13 / 1 | 1 | 14 |
| MapClosures native | 6,028 | 372 / 0 | 0 | 372 | 351 / 21, 21 | 372 / 0, 0 | 6,033 / 367 / 0 | 0 | 367 |
| MapClosures, same data | 4,807 | 365 / 1 | 1 | 366 | 365 / 1, 1 | 365 / 1, 1 | 5,004 / 168 / 1 | 1 | 169 |

#### MulRan Sejong, corrected truth

Translation error bands of the answers (m; own queries); "0-2 over 5 deg" = in 0-2 m with the angle above 5 deg (near under the paper's classes).

| Method | Answers | 0-2 | 2-5 | 5-15 | 15-30 | >30 | 0-2 over 5 deg | Control answers |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 11,521 | 11,369 | 2 | 150 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, single scan, with F | 11,489 | 11,337 | 2 | 150 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, accumulation, two tests | 12,520 | 12,345 | 25 | 150 | 0 | 0 | 0 | 0 of 2,146 |
| Ours, accumulation, with F | 12,505 | 12,330 | 25 | 150 | 0 | 0 | 0 | 0 of 2,146 |
| BEVPlace++ | 12,149 | 11,300 | 148 | 237 | 85 | 379 | 0 | 0 of 2,146 |
| EgoNN | 2,673 | 2,567 | 8 | 94 | 0 | 4 | 0 | 0 of 2,146 |
| ImLPR | 8,515 | 7,589 | 486 | 250 | 42 | 148 | 9 | 0 of 2,146 |
| UniLGL | 2,545 | 2,216 | 100 | 132 | 22 | 75 | 1 | 0 of 2,146 |
| UniLGL, 10 scans | 3,035 | 2,803 | 109 | 103 | 4 | 16 | 1 | 0 of 2,146 |
| Scan Context | 8,780 | 8,413 | 40 | 170 | 13 | 144 | 0 | 0 of 2,146 |
| STD | 1,727 | 1,267 | 57 | 112 | 47 | 244 | 0 | 0 of 2,146 |
| BTC | 2,781 | 2,677 | 3 | 70 | 2 | 29 | 0 | 0 of 2,146 |
| SegMap native | 157 | 89 | 32 | 19 | 6 | 11 | 22 | 0 of 2,146 |
| SegMap, same data | 72 | 50 | 6 | 6 | 2 | 8 | 6 | 0 of 2,146 |
| SegMap, 10 scans | 35 | 21 | 2 | 8 | 3 | 1 | 3 | 1 of 2,146 |
| MapClosures native | 4,414 | 4,309 | 23 | 82 | 0 | 0 | 1 | 0 of 2,146 |
| MapClosures, same data | 1,251 | 1,214 | 14 | 23 | 0 | 0 | 35 | 0 of 2,146 |

Classes. (i) paper: found / near / wrong, False = wrong + control answers. (ii) near counted as false: False = near + wrong + control answers. (iii) wrong line at 10 m and at 30 m. Planar: x, y, yaw (2 m, 5 deg of yaw, wrong beyond 15 m horizontal).

| Method | Found | (i) near / wrong | (i) False | (ii) False | (iii) 10 m: near / wrong, False | (iii) 30 m: near / wrong, False | Planar found / near / wrong | Planar False | Planar, near false |
|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan, two tests | 11,369 | 152 / 0 | 0 | 152 | 152 / 0, 0 | 152 / 0, 0 | 11,369 / 152 / 0 | 0 | 152 |
| Ours, single scan, with F | 11,337 | 152 / 0 | 0 | 152 | 152 / 0, 0 | 152 / 0, 0 | 11,337 / 152 / 0 | 0 | 152 |
| Ours, accumulation, two tests | 12,345 | 175 / 0 | 0 | 175 | 175 / 0, 0 | 175 / 0, 0 | 12,347 / 173 / 0 | 0 | 173 |
| Ours, accumulation, with F | 12,330 | 175 / 0 | 0 | 175 | 175 / 0, 0 | 175 / 0, 0 | 12,332 / 173 / 0 | 0 | 173 |
| BEVPlace++ | 11,300 | 385 / 464 | 464 | 849 | 353 / 496, 496 | 470 / 379, 379 | 11,301 / 384 / 464 | 464 | 848 |
| EgoNN | 2,567 | 102 / 4 | 4 | 106 | 102 / 4, 4 | 102 / 4, 4 | 2,567 / 102 / 4 | 4 | 106 |
| ImLPR | 7,580 | 745 / 190 | 190 | 935 | 716 / 219, 219 | 787 / 148, 148 | 7,581 / 746 / 188 | 188 | 934 |
| UniLGL | 2,215 | 233 / 97 | 97 | 330 | 220 / 110, 110 | 255 / 75, 75 | 2,215 / 233 / 97 | 97 | 330 |
| UniLGL, 10 scans | 2,802 | 213 / 20 | 20 | 233 | 212 / 21, 21 | 217 / 16, 16 | 2,802 / 213 / 20 | 20 | 233 |
| Scan Context | 8,413 | 210 / 157 | 157 | 367 | 201 / 166, 166 | 223 / 144, 144 | 8,413 / 210 / 157 | 157 | 367 |
| STD | 1,267 | 169 / 291 | 291 | 460 | 137 / 323, 323 | 216 / 244, 244 | 1,269 / 167 / 291 | 291 | 458 |
| BTC | 2,677 | 73 / 31 | 31 | 104 | 73 / 31, 31 | 75 / 29, 29 | 2,677 / 73 / 31 | 31 | 104 |
| SegMap native | 67 | 73 / 17 | 17 | 90 | 66 / 24, 24 | 79 / 11, 11 | 118 / 22 / 17 | 17 | 39 |
| SegMap, same data | 44 | 18 / 10 | 10 | 28 | 18 / 10, 10 | 20 / 8, 8 | 56 / 6 / 10 | 10 | 16 |
| SegMap, 10 scans | 18 | 13 / 4 | 5 | 18 | 12 / 5, 6 | 16 / 1, 2 | 23 / 8 / 4 | 5 | 13 |
| MapClosures native | 4,308 | 106 / 0 | 0 | 106 | 106 / 0, 0 | 106 / 0, 0 | 4,311 / 103 / 0 | 0 | 103 |
| MapClosures, same data | 1,179 | 72 / 0 | 0 | 72 | 72 / 0, 0 | 72 / 0, 0 | 1,226 / 25 / 0 | 0 | 25 |

