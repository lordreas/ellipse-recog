# Removal of method parts without a shown effect (2026-12-31)

Rule of the author (2026-12-30): a part of the method with no shown effect is removed. The verdicts come from
[ablations_final.md](ablations_final.md) (sections 2.3, 3.3, 5.1). This document records each removal on the branch
`exp/removals` (from `devel` 0f98a1b5 plus the three ablation commits). One commit per removal. Not merged.

## 1. What was run

- **Regression**: the 1,382 development rows of the final engine (KITTI 13 own map 422 rows, NCLT 2012-05-26 against
  2012-01-15 422 rows, Wild-Places Venman q04_m03 538 rows; single scan, earlier scans, map-only statistics of 120
  views per map, computed again with the changed code), compared with the stored rows `data/work/cleanup/ef31_rebased`
  (script `data/work/removals_final/regress.py`, a copy of `data/work/cleanup/regress.py` that writes under
  `data/work/removals_final/<tag>`).
- **Two-set sample**: group B of ablations_final.md (NCLT 2012-05-26 against 2012-01-15, control against the KITTI 00
  map; MulRan Riverside03 against Riverside01, control against DCC01; 1,000 own queries per set, 564 and 531 control
  queries; single scan; final decision S, G, Fc >= 3 with the statistics of the map's own views, the map-only step
  run again with each code state). Command: `scripts/proof/ablations_final.py run --var default --set nclt|mulran`
  with `ABLATIONS_OUT=data/work/removals_final/sample` and `ABLATIONS_STAGE=<code state>`.
- **Tests**: `uv run --all-extras pytest` in the worktree.
- Development data only. No test set, no held-out data.
- **Times**: median wall time per own query of the sample, taken in the shared runs. The GPU was shared with two
  held-out chains and two baseline chains (up to 29.5 of 32.6 GB in use by other jobs): the times are indicative only.
  Times of the same window are compared (the variant runs on the base code, section 2).

Metric: TP = answer within 2 m and 5 deg of the truth; FP = every other answer; W = FP more than 15 m off (at a wrong
place); control answers = answers to control queries (always FP).

## 2. Confirmation of the ablation base on the final engine

Code: `exp/removals` 486f9424 (devel 0f98a1b5 + ablation commits + output switch of the sample script). Default run of
the sample: the same pick, the same five counts, the same lead, the same object counts and the same pose on every one
of the 1,000 + 564 + 1,000 + 531 queries as the stored rows of the sensitivity study; the map-only files equal in
every array. Regression 1,382 rows: 0 differences, largest numeric difference 0. Tests: 566 passed, 7 skipped.

The variants that decide a removal, run again on the final engine (same window):

| Variant | NCLT TP / FP / W | ctl | MulRan TP / FP / W | ctl | ms NCLT / MulRan |
|---|---|---|---|---|---|
| default | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 3.7 / 3.0 |
| residual test off (`fit_radius_off`) | 797 / 1 / 0 | 0 | 279 / 174 / 0 | 0 | 3.5 / 3.0 |
| regroup off (`regroup_off`) | 799 / 1 / 0 | 0 | 280 / 167 / 0 | 0 | 3.1 / 2.7 |
| shifts only (`copies_shifts`) | 798 / 1 / 0 | 0 | 281 / 180 / 0 | 0 | 3.5 / 3.0 |

Equal to ablations_final.md 3.3 in every count (that table came from devel 024a16a6): the engine changes of 0f98a1b5
change no answer of the sample. Map GPU memory is lower than in 3.3 (141 / 119 MB against 174 / 135 MB): the unread map
entries are no longer loaded (d64f4b63). Pose error of the NCLT TPs with the regroup off: median 0.139 m against
0.133 m, 90 % 0.294 m against 0.261 m (rotation unchanged, 1.40 / 2.56 deg against 1.41 / 2.58 deg).

## 3. Removals

### 3a. Residual test of 0.5 m

- Change: `configs/lidar_benchmarks/unified.toml`, rows `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car`:
  `spatial.fit_radius` 0.5 -> 1000 m.
- Why a configuration value and not a code removal: the test sits in the triple kernels (`scale.cu` `tri_fit_c`,
  `s2_bins`, `s2_bins2`; `triples.cu` `tri_fit`) and in the PyTorch engine, and the aerial demo runs the same kernels
  with its own radius (3.0 in `configs/aerial/sat_final`). Removing the code changes the aerial demo. 1000 m is above
  every residual of a triple with sides of at most 40 m (the rms residual of the best fit is at most the spread of the
  two triangles about their centres, tens of metres), so the test cannot reject a candidate. `tuplehash.SpatialConfig` accepts finite values only (`inf` is refused; not
  changed here: tuple-hash code).
- Regression: 0 differences in 1,382 rows, largest numeric difference 0.
- Sample: NCLT 797 / 1 / 0, 0 control; MulRan 279 / 174 / 0, 0 control; every query bit-equal to the base (pick,
  counts, pose).
- Time: same window as the base (section 2): 3.5 / 3.0 ms against 3.7 / 3.0 ms. The run of the changed code took
  6.9 / 6.6 ms under a heavier GPU load.
- Tests: 516 passed, 37 failed, 14 errors, 6 skipped in a run beside the regression and the sample; every failure and
  error is a CUDA out-of-memory error (GPU full of other jobs). Repeated alone: see section 5.
- Verdict: safe, same answers.
