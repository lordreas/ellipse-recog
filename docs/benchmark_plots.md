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
