# Benchmark plots (2026-12-04)

Figures under `data/work/demos/lidar_benchmarks/figures/` (PNG at 200 dpi and PDF). Scripts:
`scripts/lidar_benchmarks/plots_pr.py` (part 1, stored results only) and `scripts/lidar_benchmarks/plots_matrix.py`
(part 2). No value of a method was changed.

## Part 1: precision-recall curves

Common definitions (from `eval_kitti.pr`, `lc_eval.pr`, `spires_baselines/evaluate.pr_curve`): answered = score at
or above the sweep value (ties form one step); true positive = an answer within the place distance of the truth (ours:
the first hypothesis); precision = true positives / answers; recall = true positives / positives. Score of ours: count /
max(count far, 1) where log10 NFA < -2. A right answer to a query without a positive is not counted. Marker = the
frozen operating point of the tables (baselines: score above the frozen threshold; ours: its own decision). One colour
per method in every figure; ours black, thick, drawn last.

| Figure | Benchmark, pooling | Positive, place distance | Reading |
|---|---|---|---|
| `pr_spires_fair` | Oxford Spires, Bodleian Library 02, submaps; own queries (333) plus the Bodleian queries on the 3 development maps (all false) | every own query; 5 m | Ours (objects + top-view corners, present vote rule, `spires_tls/fair/hyps_C_*`) holds precision 1 to recall 0.75; only the fine-tuned BEVPlace++ goes further. |
| `pr_spires_val` | Oxford Spires validation, submaps; own plus control queries | every own query; 5 m | Ours (objects, single view) against the baselines on the development sites (`evaluate.ours_frame`). |
| `pr_kitti_stage1` | KITTI stage 1, test 00, 02, 05, 06, 08 pooled | map frame within 5 m; 5 m | KISS-Matcher has every 5th query only. |
| `pr_kitti_lc` | KITTI loop closure (part A, main rule), test sequences pooled | earlier frame within 5 m outside the exclusion; 5 m (STD / BTC: key frames) | Ours and BEVPlace++ are near precision 1 over most of the recall. |
| `pr_mulran_lc` | MulRan loop closure, KAIST01-03, DCC03, Riverside02 pooled | revisit 3 m (LoGG3D-Net rule) | Ours reaches the highest recall at precision 1. |
| `pr_mulran_xs` | MulRan DCC01 -> 02 and Riverside01 -> 02 pooled | map entry within 5 m; answer within 5 m | Curve definition of stage 1 applied to the `xs_eval` rows (xs_eval has no curve of its own). |
| `pr_nclt` | NCLT, six test sessions against 2012-01-15 pooled | as MulRan across sessions | Ours, car values (solid) and scanner values (dashed grey, `nclt_xs/runs/ours_scanner`); BEVPlace++ and EgoNN reach higher recall. |

### Two definitions, two figures per benchmark (consistency check, 2026-12-04)

Each benchmark has two figures: `<name>` (title "place within 5 m"; MulRan loop closure 3 m) and `<name>_pose`
(title "pose within 2 m and 5 deg"). Swept score: ours count / max(count far, 1); BEVPlace++, EgoNN, KISS-Matcher the
RANSAC inlier count (the `score` field, the same quantity as the frozen threshold); Scan Context 1 - distance; STD /
BTC the verification score. The marker is at score above the frozen threshold of the same field (ours: own decision).
Pose figure: only rows with a pose answer; ours on Spires validation has no pose figure trace (`ours_frame` keeps no
pose error).

Why the markers differ from the "found" of the result tables:

- Recall counts only queries with a positive (a revisit or map entry within the place distance), and a right answer
  to a query without a positive is not counted (rule of `eval_kitti.pr` / `lc_eval.pr`). The table's "found" counts
  every query with a pose within 2 m and 5 deg.
- KITTI loop closure: ours finds 2,582 in the table, but only 1,796 answers are to queries with a revisit; 786 right
  poses are to queries with no earlier frame within 5 m outside the exclusion (A.3: "Found can exceed the revisits").
  On the revisit queries BEVPlace++ answers more (2,135 of 2,181 against 1,795). Both statements are true; the
  first figure measures place recall on revisits, the table measures right poses on all queries.
- MulRan loop closure: same effect (ours 9,954 found, 7,257 on revisit queries).
- KITTI stage 1, MulRan across sessions: the place curve (5 m) counts more true positives than the pose curve; the
  pose figure matches the table rule.
- KITTI stage 1, KISS-Matcher: run on 05 and 06 only (every 5th query); its 12 found answers (05) are to queries
  with no map frame within 5 m, so its marker is at recall 0.
- Spires: positives = every own query; place and pose agree with the tables (ours fair: 126 / 126).
- No marker was at a wrong threshold, so no marker was moved. The change is the added pose figures and this table.

Values at the marker (`figures/pr_markers.md`):

| Figure | Method | Positives (recall denominator) | True positives at the marker | Answers at the marker | Found (2 m, 5 deg, every query) at the frozen point |
|---|---|---|---|---|---|
| pr_spires_fair / _pose | BEVPlace++ (fine-tuned) | 333 | 267 / 260 | 267 | 260 |
| pr_spires_fair / _pose | BTC | 333 | 134 / 130 | 140 | 130 |
| pr_spires_fair / _pose | ours | 333 | 126 / 126 | 126 | 126 |
| pr_spires_val | ours | 928 | 298 | 298 | - |
| pr_spires_val / _pose | BEVPlace++ (fine-tuned) | 928 | 631 / 601 | 643 | 601 |
| pr_kitti_stage1 / _pose | BEVPlace++ | 2,007 | 1,950 / 1,587 | 1,996 | 1,701 |
| pr_kitti_stage1 / _pose | ours | 2,007 | 1,619 / 1,367 | 1,721 | 1,750 |
| pr_kitti_lc / _pose | BEVPlace++ | 2,181 | 2,135 / 2,119 | 2,137 | 2,242 |
| pr_kitti_lc / _pose | EgoNN | 2,181 | 1,770 / 1,755 | 1,790 | 1,755 |
| pr_kitti_lc / _pose | Scan Context | 2,181 | 1,410 / 1,380 | 1,426 | 1,380 |
| pr_kitti_lc / _pose | STD (key frames) | 206 | 80 / 79 | 104 | 112 |
| pr_kitti_lc / _pose | BTC (key frames) | 206 | 78 / 77 | 89 | 95 |
| pr_kitti_lc / _pose | ours | 2,181 | 1,795 / 1,795 | 1,796 | 2,582 |
| pr_mulran_lc / _pose | BEVPlace++ | 7,648 | 6,736 / 6,732 | 6,736 | 6,963 |
| pr_mulran_lc / _pose | EgoNN | 7,648 | 6,880 / 6,880 | 6,880 | 6,973 |
| pr_mulran_lc / _pose | ours | 7,648 | 7,257 / 7,233 | 7,258 | 9,954 |
| pr_mulran_xs / _pose | BEVPlace++ | 6,520 | 4,265 / 2,821 | 5,356 | 2,823 |
| pr_mulran_xs / _pose | ours | 6,520 | 4,170 / 2,830 | 5,311 | 2,930 |
| pr_nclt / _pose | BEVPlace++ | 24,168 | 19,742 / 19,405 | 19,760 | 19,872 |
| pr_nclt / _pose | ours, car values | 24,168 | 6,503 / 6,414 | 6,503 | 6,676 |
| pr_nclt / _pose | ours, scanner values | 24,168 | 12,216 / 12,100 | 12,218 | 12,876 |

The full list (every method, both figures) is in `figures/pr_markers.md`.

Not drawn: every method on every benchmark has a score, so no trace is a single point. On NCLT the Scan Context
operating point has no marker: its frozen threshold 1.0 gives no answer (precision undefined).

## Part 2: query-against-map matrix

The forest paper (Oh et al., "Evaluation and Deployment of LiDAR-based Place Recognition in Dense Forests", IROS
2024, Fig. 5) shows heatmaps of the descriptor distance between all query and database descriptors, next to the
ground truth; a good descriptor repeats the ground-truth pattern, a bad one is scattered.

Same figure for KITTI 00, stage-1 split: rows = queries (frames 3200 to the end, 1,341), columns = the 2 m map
keyframes of frames 0-2999 (the map of ours). Separate figures of the same size:

| Figure | Content | Reading |
|---|---|---|
| `matrix_kitti00_truth` | 1 where the query lies within 5 m (3D) of the keyframe | Three revisit segments. |
| `matrix_kitti00_ours` | Frozen stage-1 ours run once more with `engine.groups = 50` only (rows not stored; `matrix_kitti00/groups50.jsonl`); per query the votes of each group at the keyframe nearest to its position, 0 elsewhere; log scale | The revisits are clear lines of high votes; the rest is sparse low votes. |
| `matrix_kitti00_bevplace` | 1 - cosine of the BEVPlace++ global descriptors (stored, `kitti_lc/desc/bevplace/00`) | Revisits are dark lines on a structured grey background. |
| `matrix_kitti00_sc` | Scan Context distance (exact `sc_distance`, all column shifts; stored `kitti_lc/desc/sc/00`) | Weaker contrast than BEVPlace++. |

Note: our matrix is sparse by design (50 groups per query), the descriptor matrices are dense.

## Part 3: unified method U against the baselines (2026-12-06)

Script `scripts/lidar_benchmarks/plots_u.py` (stored results; the rows and rules of `u_test_eval.py`). Figures
`u_pr_<bench>_papers` (papers' rule: over the queries with a positive, right = answer within R, false = answer beyond
R) and `u_pr_<bench>_all` (all queries: right = pose within 2 m and 5 deg, false = answer beyond 15 m or any answer to
a control query, recall over all own queries). Precision = right / (right + false). Traces: ours (U, single view; black,
thick, whole score range), ours with accumulation (black, dashed), ours with the vote rule (grey, thin), BEVPlace++,
EgoNN, Scan Context, STD, BTC; marker = frozen operating point. Benchmarks: kgl (KITTI global localisation), klc,
mlc, mxs, nclt, spires (Bodleian unseen site: U = count rule row 3, 243 / 0 / 0; accumulation = row 4, 304 / 3 / 0;
controls = Bodleian queries on the 3 development maps and development queries on the Bodleian map).

### KITTI global localisation: pose file

The U runs (`ours_u`, `ours_ua`) of KITTI global localisation are in `kitti_baselines/runs/` (the root): `run_kitti.py`
writes there when `KITTI_POSES` is not `semantic`, so the first U run used the OLD KITTI pose file. U and U with
accumulation were run again with SemanticKITTI poses on 2026-12-06 (`kitti_baselines/sem/`, commit 860af32 of
`nclt-diagnosis`); every method now has a SemanticKITTI run. Two figure pairs:

- `u_pr_kgl_sem_*`: SemanticKITTI, every method (main figure).
- `u_pr_kgl_*`: old KITTI pose file, every method (kept for reference).

Corrected numbers, SemanticKITTI poses (form (a): TP by place / by pose (answers, wrong) of the positives; recall at
100% precision %. Form (b): found / near / wrong, c = control answers, of all queries; recall at 100% precision %):

| Method | (a) papers' rule | (b) all queries |
|---|---|---|
| BEVPlace++ | 1,996 / 1,983 (1,996, 0) of 2,040; 99.7 | 2,102 / 13 / 0, c 0 of 7,135; 29.7 |
| EgoNN | 1,838 / 1,824 (1,838, 0) of 2,040; 95.0 | 1,831 / 14 / 18, c 0 of 7,135; 20.3 |
| Scan Context | 1,373 / 1,343 (1,376, 3) of 2,040; 21.0 | 1,343 / 33 / 0, c 0 of 7,135; 19.4 |
| STD | 1,204 / 1,182 (1,253, 49) of 2,040; 8.1 | 1,338 / 42 / 39, c 9 of 7,135; 9.9 |
| BTC | 986 / 985 (987, 1) of 2,040; 45.5 | 1,013 / 2 / 13, c 2 of 7,135; 13.1 |
| KISS-Matcher (every 5th query) | 2 / 2 (2, 0) of 409; 1.7 | 17 / 0 / 0, c 0 of 1,431; 1.9 |
| Ours, vote rule | 1,674 / 1,674 (1,674, 0) of 2,040; 82.1 | 2,224 / 0 / 0, c 1 of 7,135; 29.4 |
| Ours (U) | 1,925 / 1,925 (1,925, 0) of 2,040; 94.4 | 2,477 / 0 / 0, c 0 of 7,135; 35.0 |
| Ours, accumulation | 1,926 / 1,920 (1,927, 1) of 2,040; 94.2 | 2,753 / 6 / 1, c 0 of 7,135; 37.8 |

With the old pose file BEVPlace++ has 23 wrong in form (a) and 1,701 found; with SemanticKITTI 0 wrong and 2,102
found. On SemanticKITTI, BEVPlace++ has more true positives in the papers' rule (1,996 against 1,925); ours finds more
over all queries (2,477 against 2,102).

### Recall at 100% precision (%), both rules

| Method | KITTI GL, SemanticKITTI (a / b) | KITTI GL, old poses (a / b) | KITTI LC | MulRan LC | MulRan across | NCLT | Spires unseen |
|---|---|---|---|---|---|---|---|
| Ours (U) | 94.4 / 35.0 | 75.6 / 28.0 | 93.1 / 17.2 | 99.1 / 45.8 | 0.0 / 35.2 | 45.9 / 65.0 | 77.5 / 73.9 |
| Ours, accumulation | 94.2 / 37.8 | 86.2 / 29.0 | 93.6 / 20.4 | 79.2 / 48.3 | 0.0 / 38.5 | 61.3 / 77.0 | 73.6 / 93.7 |
| Ours, vote rule | 82.1 / 29.4 | 0.8 / 24.5 | 82.3 / 14.0 | 94.9 / 43.2 | 0.0 / 36.3 | 26.9 / 23.9 | - |
| BEVPlace++ | 99.7 / 29.7 | 50.5 / 24.0 | 99.7 / 12.0 | 90.4 / 33.6 | 0.0 / 16.8 | 64.6 / 61.5 | 51.4 / 51.4 |
| EgoNN | 95.0 / 20.3 | 89.6 / 18.0 | 94.0 / 4.2 | 93.7 / 34.2 | 0.6 / 8.1 | 10.8 / 9.2 | 15.9 / 12.0 |
| Scan Context | 21.0 / 19.4 | 21.4 / 16.6 | 19.8 / 7.1 | 78.5 / 24.6 | 0.3 / 11.4 | 0.0 / 0.0 | 13.5 / 0.6 |
| STD | 8.1 / 9.9 | 3.2 / 7.9 | 38.8 / 4.6 | 7.2 / 1.4 | 0.0 / 0.0 | 0.7 / 0.6 | 0.0 / 3.6 |
| BTC | 45.5 / 13.1 | 22.8 / 11.7 | 37.9 / 3.6 | 70.9 / 3.3 | 0.5 / 0.4 | 0.3 / 1.8 | 37.5 / 37.2 |

Values per marker: `figures/u_r100_all.md`, `figures/u_r100_sem_kgl.md`. Spires: public BEVPlace++ and EgoNN weights
(the fine-tuned rows are in part 1); the vote rule of ours is not a row of the fair-test prep files.

### Map size

`mapsize_<set>_found` and `mapsize_<set>_time` for kitti00, dcc02, nclt0204: found answers and median time per query
against map length (km, log axis; time log axis), row "all" of `data/work/demos/mapsize/report.md`, steps own and
10-300 km; a run that hit the limit ends its trace. The out-of-map rows (x<km>) are not drawn.

Markers, KITTI GL SemanticKITTI (right / false at the marker): ours (a) 1,925 / 0, (b) 2,477 / 0; accumulation (a)
1,926 / 1, (b) 2,753 / 1; BEVPlace++ (a) 1,996 / 0, (b) 2,102 / 0 (`figures/u_r100_sem_kgl.md`).

## Part 4: threshold from the map (2026-12-07)

`plots_u.py pr2 <set>` (KITTI global localisation with `KITTI_POSES=semantic`): figures `pr2_<set>_papers` and
`pr2_<set>_all` for kgl, klc, mlc, mxs, nclt. Traces: ours, threshold from the map (score min(S, G), S and G as
`map_null.cmd_test`, dot at S >= 3 and G >= 3); ours, one threshold pair per data set; ours with accumulation;
BEVPlace++, EgoNN, Scan Context, STD, BTC. Rules as part 3. Values per dot: `figures/pr2_markers.md`. The dots of
the map threshold give the counts of docs/map_null.md section 7 on every set.
