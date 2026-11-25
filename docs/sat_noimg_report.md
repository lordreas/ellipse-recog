# Held-out run of the decision without images (agent "noimg", 2026-11-25)

Declared variant: `docs/scale_plan.md` section 10.24 (binding). Rules: `data/work/demos/_status/agent_rules_v5.md`.
Progress file: `data/work/demos/_status/noimg.md`. Run ids and files: `ni`. One run on the report part (203 queries,
2,460 km2), approved by the user. No image, no tile and no truth enters the check or the decision; the image motion
chain between drone frames is part of the method. The truth enters only the labels at the end.

## 1. Pipeline

1. **Lists:** triples with 12 query neighbours, the best 1,000 hypotheses of the vote per query in tail order
   (`-ordnfa`), single images and strips of 7, each with its not-in-map control (`-nim`: the flight pieces left out;
   every answer is false).
2. **Second geometric check** (`aerial/check2.py`, `check2.DEFAULTS`: refit with scale 0.93-1.03; `g2_check.py`
   `--N 300`): the best 300 hypotheses are refitted on the dense corner set of the map
   (`cache/g2/countset_harris05_d12k_ow4_h24800.npz`, 28.6 million corners, built once by `g2_mapcache.py` from the
   corner chunk files, no tile) and scored. **score2 = `lsd` = `llr_dd + llr_rev_dd`** (soft count both ways with
   the local direction density). The re-scored list (`g2_eval.py --write-list lsd`) holds the 300 hypotheses sorted
   by score2 with the refined poses.
3. **Decision** (`scripts/aerial/ni_decide.py`; all rules on the first hypothesis of each re-scored list):
   - **one view:** the first hypothesis is accepted if score2 > threshold (tail rule 1e-3);
   - **two views:** the first hypotheses of the query and of its partner agree (image motion chain, 10 m + 10% of
     the distance between the views, 5 deg). The partner is the nearest query of the same flight block whose
     footprint overlaps that of the query by at most 0.1 (overlap from the image motion), at most 40 query steps
     away (`sq_eval.indep_members`). Two forms: earlier views only (`past`), or a later view allowed (`both`; the
     answer waits for that view). A query without such a partner is not answered by this rule;
   - **union:** one view, otherwise two views. The answer is always the first hypothesis of the query itself.
   - **control:** the same decision on the control lists with the same partners; every acceptance is false.
4. **Labels** (evaluation only): truth `Frames.true_similarity` (as `sq_eval.py`; on the tune part the labels equal
   those of `g2_eval.py`, which reads the `queries.npz` truth: te, true first and true in 300 in all 204 queries). Found = within 10 m and 5 deg (refined pose); wrong place =
   beyond 50 m; near = the rest. "True in 300" = a hypothesis of the best 300 of the vote list within 10 m and 5 deg
   by its list pose; "true first" = the first hypothesis after the check is found.

## 2. Validation on the tune part (204 queries; half-split thresholds of `g2_eval.py`)

`ni_decide.py decide --thr-halves`: the threshold of each query comes from the other half (even / odd query
index), as in `g2_eval.evaluate`. Found / near / wrong place / control acceptances:

| Rule | Single images | Strips of 7 | Declared (10.23) |
|---|---|---|---|
| true in 300 / true first | 179 / 178 | 184 / 184 | 179 / 178, 184 / 184 |
| one view | 139 / 0 / 0 / 0 | 155 / 0 / 0 / 0 | 139, 155; 0 wrong, 0 control |
| two views, earlier only (answerable) | 107 / 2 / 0 / 0 (143) | 85 / 1 / 0 / 0 (101) | 107 of 143, 85 of 101 |
| two views, later allowed (answerable) | 151 / 2 / 0 / 0 (204) | 145 / 1 / 0 / 0 (180) | 151 of 204, 145 of 180 |
| union, earlier only | 163 / 2 / 0 / 0 | 171 / 1 / 0 / 0 | 163, 171 |
| union, later allowed | 177 / 2 / 0 / 0 | 180 / 1 / 0 / 0 | 177, 180 |

Every number reproduces. Per query, the files agree with the stored files of the agents "geo2" and "seq": the
acceptance, score2, threshold and te of the rule of one view with `g2-*-rts-lsd-n300-tail.csv`; the partner, its gap
and the acceptance of two views with `sq-g2-*-image-indep[-both].csv` (N = 1, overlap 0.1, 10 m + 10%, 5 deg).
Changes to existing scripts (behaviour unchanged, checked):
- `sq_eval.py`: the selection of independent views moved out of `main` into the function `indep_members`; a rerun of
  the 4 indep stages of the re-scored lists gives CSV files identical to the stored ones.
- `g2_eval.py`: `load(truth=False)` and the option `--no-truth` (writes the re-scored lists, reads no truth);
  re-scored lists written this way from the tune statistics are identical to the 4 stored tune lists.

## 3. Frozen before the report run (2026-11-25 15:03)

Thresholds of the rule of one view: tail rule 1e-3 (`g2_eval.tail_threshold`: exponential tail of the score2 of all
wrong hypotheses, beyond 50 m, fitted above their 99th percentile, 1e-3 false acceptances per query with N = 300
wrong hypotheses) from ALL 204 tune queries and from their control; the larger of the two values
(`results/ni-thresholds.json`):

| | in-map | control | **frozen threshold** | halves (for comparison) |
|---|---|---|---|---|
| single images (`g2-stats-tk2460-t12-s0-rts`) | 88.5740 | 88.2211 | **88.5740** | 86.7 / 92.3 |
| strips of 7 (`g2-stats-tk2460s-t12-s3-rts`) | 71.3677 | 72.2473 | **72.2473** | 67.7 / 76.2 |

Every other parameter as on the tune part: score2 expression `llr_dd + llr_rev_dd` (`score2_expr` = `lsd` of
`pc-hyp1000-g2-tk2460-t12-s0-rts.npz`); check `check2.DEFAULTS` (tol_deg 10, radii 3 / 2 / 1 m, 2 iterations,
scale 0.93-1.03, min_pairs 4, count radii 2 / 1.5 / 1 / 0.7 m, dens_r 20 m, sigma 0.75 m, sigma_deg 3.5, prior
0.45 / 0.25, margin 24 m); N = 300; two views: 1 partner, overlap at most 0.1, at most 40 steps, 10 m + 10% of the
distance, 5 deg, N = 1; found 10 m and 5 deg, wrong place beyond 50 m.

With the frozen thresholds the tune part gives (in-sample; `results/ni-tune-frozen-*`): one view 138 / 155, union
163 / 177 (single images, earlier only / later allowed) and 170 / 180 (strips); 0 wrong place, 0 control.

**Image motion chain of the report part** (`ni_decide.py chain`; no result file read): the 203 report frames are
processed frames and form 3 flight blocks: frames 2691-4816 (86 queries, 212 s), 6941-9091 (87 queries, 215 s),
10916-11641 (30 queries, 72 s). Every link of the motion table between consecutive frames of each block, including
the members of the strips (3 frames on each side), exists and has 182 or more inliers. Nothing had to be built.

## 4. Report part (203 queries, 2,460 km2; the one run, 2026-11-25 15:04-15:08)

Found / near / wrong place / control acceptances (203 control queries); thresholds of section 3. Counts recomputed
from the per-query files (`results/ni-report-*.csv`).

| | Single images | Strips of 7 |
|---|---|---|
| true place among the best 300 | 107 | 117 |
| true place first after the check | 104 | 117 |
| rule of one view (tail 1e-3, threshold 88.57 / 72.25) | 83 / 0 / 0 / 0 | 101 / 0 / 0 / 0 |
| rule of two views, earlier views only (answerable queries) | 56 / 0 / 0 / 0 (169) | 55 / 0 / 0 / 0 (139) |
| rule of two views, later view allowed (answerable queries) | 66 / 0 / 0 / 0 (203) | 68 / 0 / 0 / 0 (196) |
| **union, earlier views only** | **85 / 0 / 0 / 0** | **109 / 0 / 0 / 0** |
| **union, later view allowed** | **99 / 0 / 0 / 0** | **109 / 0 / 0 / 0** |
| image check of the best 300 (section 10.22) | 106 / 0 / 0 / 0 | 115 / 0 / 0 / 0 |
| geometry rule of the engine, 8 bins (section 10.22) | 25 / - / 0 / 0 | 34 / - / 0 / 0 |

Lead's expectation (section 10.24, written before the run) for the union with a later view allowed: about 90 single
images and about 100 strips; 0 wrong place and 0 control acceptances.

## 5. Checks of the run

- **Re-runs on the report part: none.** `scripts/aerial/ni_runs.sh` ran once (log `results/ni-report-run.log`); no
  parameter was changed.
- The frames of every per-query file are the 203 report frames (`run.part_frames`, the order of the engine runs).
- The query corners of the check equal `n_count` of the engine runs (`r3_h24800_p5o200_t12q4k-s0`,
  `r3_h24800_p5o200_t12q8k-s7`) in 203 of 203 queries for both query types.
- Labels: the te of the first hypothesis is the same with the truth of `Frames.true_similarity` and with the truth
  of the engine runs' `queries.npz` (largest difference 0 m). The control holds no true hypothesis (checked in
  `ni_decide.label`). The control has the same partners as the in-map lists.
- The true place among the best 300 (107, 117) equals the count of section 10.22 for the same lists.

## 6. Cost

- Second check: 2.7 ms per hypothesis (single images) and 3.2 ms (strips), mean, one processor thread, with all
  statistics of `check2` (score2 uses only a part of them); 0.81 s and 0.97 s per query for N = 300. Measured with
  5 workers of this run and a load average of about 1.5 before the run.
- Decision for all 203 queries: 0.5 s (single images) and 12 s (strips, mostly the footprint overlaps of the 7
  members), one thread.

## 7. Files and commands

- Code: `scripts/aerial/ni_decide.py` (decision, freeze, chain check), `scripts/aerial/ni_runs.sh` (the report run);
  `sq_eval.indep_members` and `g2_eval.load(truth=False)` / `--no-truth` (behaviour of the tune runs unchanged).
- Thresholds: `results/ni-thresholds.json`.
- Report part: statistics `results/g2-stats-r3-report-t12-{s0,s3}[-nim]-rts.npz`; re-scored lists
  `results/pc-hyp1000-g2-r3-report-t12-{s0,s3}[-nim]-rts.npz`; per-query files
  `results/ni-report-{s0,s3}-{past,both}[-nim].csv`; counts `results/ni-report-{s0,s3}.json`.
- Tune part: `results/ni-tune-{s0,s3}-{past,both}[-nim].csv` (half-split thresholds) and
  `results/ni-tune-frozen-{s0,s3}-...` (frozen thresholds, in-sample).
- Columns of the per-query files: `frame, block, qidx, half, score2` (of the first hypothesis), `thr, one_view,
  partner` (-1 = none), `partner_gap` (query steps, > 0 = earlier), `two_views, accepted` (union), `te, re,
  true_in_300, true_first, found, near, wrong_place` (of the union; the count of one rule = that rule's column with
  `true_first`, or `te` > 50 m for a wrong place).
- Commands (from the worktree root):

      M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
      $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-tk2460-t12-s0-rts.npz --strip 0 \
          --source pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz --thr-halves tk2460-t12-s0-rts --tag tune-s0
      $M scripts/aerial/ni_decide.py decide --list pc-hyp1000-g2-tk2460s-t12-s3-rts.npz --strip 3 \
          --source pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa.npz --thr-halves tk2460s-t12-s3-rts --tag tune-s3
      $M scripts/aerial/ni_decide.py freeze --stats tk2460-t12-s0-rts tk2460s-t12-s3-rts --out ni-thresholds
      $M scripts/aerial/ni_decide.py chain --part report --strip 3
      bash scripts/aerial/ni_runs.sh        # the report run (refuses to run again)

## 8. Not verified

- The image check (106 / 115) and the geometry rule of the engine (25 / 34) are copied from section 10.22, not
  recomputed.
- The map corner cache (`g2_mapcache.py`) was not rebuilt: the file of the agent "geo2" covers the same map box and
  was used as it is.
- The check prints a RuntimeWarning for `spread_m2` (square root of a negative value in some hypotheses; not in the
  tune log `cache/g2/runs_tk2460.log`). This statistic does not enter score2 or the validity of a hypothesis
  (`c2`); its cause was not examined.
