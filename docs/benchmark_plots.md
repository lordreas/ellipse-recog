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
