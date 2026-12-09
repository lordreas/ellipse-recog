# Third count form: queries selected by scan overlap with the map (2026-12-09)

Request of the user: count only the queries that can be answered, as the papers do, but select them by the overlap
of the query scan with the map instead of the distance to the nearest map scan (the papers' rule: a map scan within
5 m; MulRan loop closure 3 m). The form should lie between our form (all queries) and the papers' rule. No method was
run again: the counts come from the stored test results. The overlap reads the ground truth and is the same for every
method. Code: [overlap.py](../scripts/lidar_benchmarks/overlap.py); outputs `data/work/demos/eval_overlap/`
(`<set>_<sequence>.parquet` per query, `overlap_eval.json`, the figure).

## 1. Definition

- **Overlap of a query** = the largest value, over the map scans whose true position is within 100 m of the query,
  of the share of the query's occupied cells that are also occupied in that map scan or in one of its 6 face
  neighbours. Both scans are moved into the world with the ground-truth poses.
- **Cells**: 0.5 m in the world frame; points up to 60 m from the sensor. **Ground removed** by a rule that no method
  uses: in every 2 m column (world x, y) the points lower than the lowest point of the column + 0.3 m.
- **Map scans**: the map entries of the benchmark, one per 2 m of travel (a 1 m spacing changes the largest share by
  little and doubles the work). Loop closure: the map at query time, that is the frames before the exclusion of the
  benchmark rule (KITTI: older than 100 frames; MulRan: older than 90 s). KITTI global localisation: the map frames of
  the sequence; MulRan across sessions: DCC01 / Riverside01; NCLT: 2012-01-15.
- **Share**: computed on 2,000 occupied cells of the query drawn at random (fixed seed per query; a query has about
  5,000 cells), so the share has a sampling error of about 1 percentage point.
- **Answerable**: overlap at least 20% (also 10%, 30%, 50%). Sensitivity: ground kept; cells of 1.0 m.
- Control queries (another place) are never answerable; their answers stay false answers.
- Per method: found / near / wrong among the answerable queries; **recall = found / answerable**; right answers
  outside the answerable set (they stay right); **false answers over all queries** (wrong places + control answers,
  unchanged); **R100** = recall with the score threshold just above the highest-scoring false answer over all
  queries.
- New set (for example MulRan Sejong, runs in the standard layout of lc.py / xs.py): `overlap.py add --name sejong
  --data mulran --kind lc --seqs Sejong01,Sejong02,Sejong03` (or `--kind xs --map Sejong01 --seqs Sejong02`), then
  `overlap.py table`. Ours needs the map-only statistics of its maps for its rows (as every test set).

## 2. Where the form lies

| Set | All own queries | Papers' positives | Answerable, overlap >= 20% | of them farther than 5 m from every map scan |
|---|---|---|---|---|
| KITTI global localisation | 7,135 | 2,040 | 2,983 | 958 (32.1%) |
| KITTI loop closure | 17,135 | 2,181 | 4,363 | 2,197 (50.4%) |
| MulRan loop closure | 21,421 | 7,648 | 11,033 | 1,933 (17.5%) |
| MulRan across sessions | 8,140 | 6,520 | 5,341 | 621 (11.6%) |
| NCLT | 27,970 | 24,168 | 26,768 | 2,636 (9.8%) |

- On four sets the form lies between the papers' positives and all queries. On MulRan across sessions it lies below
  the papers' positives: there the ground-truth poses of the two sessions disagree by several metres (every method
  gives many answers 5-15 m from the truth there, docs/unified_method.md), and the overlap computed with these poses
  is low. The count form inherits this.
- Answerable queries against the threshold (main variant; ground kept / cells of 1.0 m at 20%):

| Set | 10% | 20% | 30% | 50% | 20%, ground kept | 20%, cells 1.0 m |
|---|---|---|---|---|---|---|
| KITTI global localisation | 3,227 | 2,983 | 2,845 | 2,578 | 3,026 | 3,142 |
| KITTI loop closure | 5,730 | 4,363 | 3,824 | 3,311 | 4,412 | 5,109 |
| MulRan loop closure | 11,251 | 11,033 | 10,678 | 8,302 | 10,994 | 11,273 |
| MulRan across sessions | 6,944 | 5,341 | 4,182 | 3,026 | 6,443 | 7,367 |
| NCLT | 27,205 | 26,768 | 26,451 | 24,841 | 26,723 | 27,175 |

- Overlap of the queries that ours (single scan) finds but that are not papers' positives:
  `data/work/demos/eval_overlap/overlap_found_not_positive.png`. KITTI and NCLT: mostly 0.55-0.85; MulRan loop
  closure: mostly 0.35-0.5 (the Ouster scans overlap less in general: at 50% only 8,302 of the 11,033 queries at 20%
  stay); MulRan across sessions 0.3-0.4.

## 3. Results at 20% overlap (stored test results)

Found / near / wrong among the answerable queries; recall %; right answers outside the answerable set; false answers
over all queries (with control); R100 %. STD and BTC run on key frames in loop closure: their KITTI loop-closure
queries are 1,713 (437 answerable), MulRan unchanged.

| Method | KITTI global loc. (2,983) | KITTI loop closure (4,363) | MulRan loop closure (11,033) | MulRan across sessions (5,341) | NCLT (26,768) |
|---|---|---|---|---|---|
| **Ours, single scan (final design)** | 2,460 / 0 / 0; **82.5**; 6; 0; 82.5 | 2,957 / 0 / 0; **67.8**; 1; 0; 67.8 | 9,889 / 27 / 0; **89.6**; 1; **1**; 89.2 | 2,886 / 1,158 / 0; **54.0**; 0; 0; 54.0 | 20,858 / 20 / 0; **77.9**; 0; 0; 77.9 |
| **Ours, accumulation** | 2,609 / 4 / 0; **87.5**; 100; 0; 87.5 | 3,159 / 3 / 0; **72.4**; 123; **1**; 69.5 | 9,952 / 120 / 0; **90.2**; 105; 0; 90.2 | 2,861 / 1,165 / 0; 53.6; 0; 0; 53.6 | 22,084 / 298 / 0; **82.5**; 21; 0; 82.5 |
| BEVPlace++ | 2,093 / 7 / 0; 70.2; 9; 0; 70.2 | 2,233 / 7 / 2; 51.2; 9; 2; 46.8 | 6,963 / 4 / 0; 63.1; 0; 0; 63.1 | 2,823 / 1,082 / 47; 52.9; 0; 47; 25.6 | 19,872 / 103 / 9; 74.2; 0; 9; 64.3 |
| EgoNN | 1,822 / 8 / 13; 61.1; 9; 18; 48.3 | 1,746 / 8 / 3; 40.0; 9; 20; 16.3 | 6,973 / 0 / 0; 63.2; 0; 0; 63.2 | 593 / 288 / 0; 11.1; 0; 0; 11.1 | 5,202 / 19 / 2; 19.4; 0; 2; 9.6 |
| Scan Context | 1,330 / 31 / 0; 44.6; 13; 0; 44.6 | 1,367 / 31 / 0; 31.3; 13; 13; 27.5 | 3,988 / 3 / 0; 36.1; 0; 0; 36.1 | 1,457 / 891 / 133; 27.3; 0; 137; 17.4 | 0 / 0 / 0; 0.0; 0; 0; 0.0 |
| STD | 1,335 / 34 / 30; 44.8; 3; 48; 23.7 | 112 / 4 / 11; 25.6; 0; 21; 18.1 | 3 / 0 / 0; 0.0; 0; 0; 0.0 | 41 / 12 / 21; 0.8; 0; 21; 0.1 | 64 / 0 / 0; 0.2; 0; 0; 0.2 |
| BTC | 1,013 / 2 / 13; 34.0; 0; 15; 31.4 | 95 / 0 / 10; 21.7; 0; 12; 14.0 | 32 / 0 / 0; 0.3; 0; 0; 0.3 | 202 / 94 / 12; 3.8; 0; 12; 0.5 | 228 / 1 / 0; 0.9; 0; 0; 0.9 |

Recall at the other thresholds (ours single scan / ours accumulation / BEVPlace++, %):

| Set | 10% | 30% | 50% |
|---|---|---|---|
| KITTI global localisation | 76.4 / 83.1 / 65.1 | 86.3 / 89.4 / 73.3 | 93.4 / 92.9 / 80.1 |
| KITTI loop closure | 51.6 / 57.1 / 39.1 | 77.3 / 79.7 / 58.2 | 88.1 / 86.0 / 66.6 |
| MulRan loop closure | 87.9 / 89.1 / 61.9 | 91.7 / 91.6 / 65.2 | 93.1 / 91.7 / 83.4 |
| MulRan across sessions | 41.6 / 41.2 / 40.7 | 67.0 / 66.2 / 65.7 | 66.2 / 62.9 / 67.2 |
| NCLT | 76.7 / 81.2 / 73.0 | 78.8 / 83.3 / 75.1 | 82.1 / 86.0 / 78.5 |

Sensitivity at 20% (recall %, ours single / accumulation / BEVPlace++): ground kept KITTI global 81.5 / 86.6 / 69.5,
KITTI loop closure 67.0 / 72.0 / 50.8, MulRan loop closure 90.0 / 90.4 / 63.3, across sessions 44.8 / 44.4 / 43.8,
NCLT 78.1 / 82.6 / 74.4; cells of 1.0 m 78.5 / 84.4 / 66.9, 57.9 / 63.6 / 43.9, 87.7 / 88.9 / 61.8, 39.2 / 38.8 /
38.3, 76.8 / 81.3 / 73.1.

Reading:
- At 20% overlap almost all our right answers lie in the answerable set (single scan: 8 of 39,058 outside;
  accumulation: 349 of 41,014 outside, the earlier scans of the window reach places the single scan does not see).
- Ours has the highest recall on every set at 20% (on MulRan across sessions the three leading rows lie within 1.1
  points); the order of the methods is the same as in our form (b) and in the papers' form (a), except on
  KITTI, where BEVPlace++ leads the papers' form.
- The threshold moves the recall a lot on KITTI loop closure (51.6% at 10%, 88.1% at 50% for ours): many queries
  there see the map from 5-30 m away with partial overlap, and these are the hard ones.
- MulRan across sessions is not a good set for this form: its ground truth makes the overlap of right answers low.

## 4. MulRan Sejong and recall at 100% precision by a full sweep (2026-12-09)

**Sejong** (map Sejong01, queries Sejong02, docs/baseline_scale.md section 5; `overlap.py add --name sejong --data mulran
--kind xs --map Sejong01 --seqs Sejong02`, 18,235 queries, 1,766 s). Counted queries at 10 / 20 / 30 / 50% overlap:
16,242 / 15,493 / 15,144 / 14,227 (positives of the papers' rule: 16,899). 6 of the 15,493 have no map scan within 5 m.

**Full sweep** (`overlap.py sweep`, `overlap_sweep.json`): the R100 of section 3 keeps the threshold of the method and
moves it only above its highest false answer. The other tables of the project (docs/map_null.md, `u_test_eval.r100`)
sweep the score over all rows. With that definition under the overlap rule: right = found answer of a counted query,
false = an answer beyond 15 m or to a control query (all queries), total = counted queries. Check: with every own query
counted, the sweep gives the all-queries values of docs/map_null.md for every method and set (38.7 / 18.3 / 48.1 / 39.9
/ 82.7 for the accumulation row).

R100 (%) by the full sweep, 20% overlap:

| Method | KITTI global (2,983) | KITTI loop (4,363) | MulRan loop (11,033) | MulRan sessions (5,341) | NCLT (26,768) | MulRan Sejong (15,493) |
|---|---|---|---|---|---|---|
| Ours, accumulation | **88.7** | 69.5 | **92.1** | **60.5** | **86.3** | 87.1 |
| Ours, single scan | 82.8 | **69.6** | 89.2 | 58.3 | 80.2 | **91.0** |
| BEVPlace++ | 70.6 | 46.8 | 65.3 | 25.6 | 64.3 | 13.7 |
| EgoNN | 48.3 | 16.3 | 66.4 | 12.4 | 9.6 | 2.6 |
| Scan Context | 46.0 | 27.5 | 47.8 | 17.4 | 0.0 | 0.3 |
| STD | 23.7 | 18.1 | 2.7 | 0.1 | 0.6 | not run |
| BTC | 31.4 | 14.0 | 6.4 | 0.5 | 1.9 | 0.2 |

At 10, 30 and 50% overlap both rows of ours are above every baseline on every set (`overlap_sweep.json`).

Recall (%) at the fixed setting of each method (found / counted, section 3) on Sejong at 20%: accumulation 66.1,
single scan 60.7, BEVPlace++ 60.9 (410 wrong answers among the counted queries), Scan Context 45.0, EgoNN 12.7, BTC
12.2. At 10 / 30 / 50%: single scan 58.9 / 60.7 / 61.9, BEVPlace++ 58.8 / 61.0 / 62.3, accumulation 64.0 / 66.3 / 67.6.

The Notion page showed the fixed-setting recall of section 3 under a heading "recall at 100% precision" for a few
hours on 2026-12-09; the table there now holds the full-sweep values above, and the fixed-setting recall is a second
table.
