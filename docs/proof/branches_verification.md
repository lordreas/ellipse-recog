# Verification of the branches exp/runtime-engine, exp/runtime-frontend and exp/pose-refine (2026-12-25)

Independent check of the claims of three branches of the night 2026-12-24/25. Every number below comes from runs made
for this check (scripts in `scripts/proof/`, logs in `data/work/proof_branches/`), not from the logs of the authors.

## 1. Result

- All three branches give the same outputs as the code they started from (`devel` 8d87568e, the merge-base of all
  three). This holds on the regression of the final design and on three query sets that the authors did not use. No
  value differs, no landmark differs.
- The front-end GPU corner step and its host fall-back give the same landmarks bit for bit on 3,238 real scans.
- **The two run-time branches do not combine cleanly with current `devel`.** A name clash in
  `gpu/lmrule_kernels.py` (`td`, section 5) breaks the third test F of `devel` when the engine branch is merged.
  Git reports no conflict. Fixed on the temporary branch `verify/runtime-both` (commit dc3fcd3b). With the fix the
  combined branch gives the same outputs as `devel`.
- The odometry variant `ds0.5_it30_sk3c` is causal. Its choice was frozen before the locked run.

## 2. Terms

- **merge-base (mb)**: `devel` 8d87568e, the start of all three branches.
- **regression**: `data/work/cleanup/regress.py` (docs/cleanup_plan.md section 4): final design on KITTI 13 (own map),
  NCLT 2012-05-26 against the 2012-01-15 map, Wild-Places Venman q04_m03. 1,382 rows: KITTI 422, NCLT 422 (300
  single-scan queries, 120 accumulated queries, 2 map-statistics rows each), forest 538. Compared values: pose T,
  score, counts, log10 NFA, top hypothesis, landmark scores of all hypotheses, pick, margin, views, S, G, answer, map
  statistics. `t5` = reference rows of the code-cleanup tag.
- **equality on new data** (`scripts/proof/branch_eq.py`): sets the authors did not use. KITTI 00 against its own
  map (frames below 3,000; queries 3,200 to the end), NCLT 2012-02-04 against the 2012-01-15 map, MulRan DCC02
  against the DCC01 map (maps of the map-size bench). Per set 300 single-scan queries, 100 accumulated queries,
  single and raw accumulated map statistics of 60 map views, S and G of every query. Per query **every** value of
  `Estimate.debug` is stored and compared bit for bit (hypotheses, group votes and counts, matches, landmark scores,
  pick, margin, NFA values; only timing excluded), plus T and score. 402 rows per set.
- **landmark files**: the landmark cache starts empty in every run (own `WORK_ROOT`), so the front-end runs live on
  every scan used (query scans, earlier scans of the accumulated windows, map keyframes of the raw map views). Every
  cache file (xyz, saliency, size, tag, kind, features) is compared byte for byte. 3,238 files, 1,008,859 landmarks.
- These are development and test sets. Only equality is reported here; no result number of any set is used or shown.

## 3. Regression of the final design (own runs, 14:47-14:58)

| comparison | rows | rows that differ | largest numeric difference |
|---|---:|---:|---:|
| t5 against mb | 1,382 | 0 | 0 |
| mb against exp/runtime-engine 60e837cb | 1,382 | 0 | 0 |
| t5 against exp/runtime-engine | 1,382 | 0 | 0 |
| mb against exp/runtime-frontend b4b08438 | 1,382 | 0 | 0 |
| t5 against exp/runtime-frontend | 1,382 | 0 | 0 |
| mb against exp/pose-refine d391c502 | 1,382 | 0 | 0 |
| t5 against exp/pose-refine | 1,382 | 0 | 0 |
| mb against devel 218567c7 | 1,382 | 0 | 0 |
| devel against verify/runtime-both dc3fcd3b | 1,382 | 0 | 0 |

Answers in every run: KITTI 195, NCLT 328, forest 537. The regression rows do not contain the object count of the
third test F (`lm_obj`), so for devel and the combined branch F is checked only in section 4.

Regression reference for the combined branch: `devel` now has F and repair A. The combined branch was compared with
a run of `devel` 218567c7 itself (tag `vb_devel`), not with t5. Repair A does not enter the regression: it reads
stored odometry files.

## 4. Equality on new data (own runs)

| comparison | rows | values compared | rows that differ | landmark files that differ |
|---|---:|---:|---:|---:|
| mb against exp/runtime-engine | 1,206 | 35,160 | 0 | 0 of 3,238 |
| mb against exp/runtime-frontend (GPU corner step) | 1,206 | 35,160 | 0 | 0 of 3,238 |
| mb against exp/runtime-frontend, forced host path | 1,206 | 35,160 | 0 | 0 of 3,238 |
| mb against exp/pose-refine (option off) | 1,206 | 35,160 | 0 | 0 of 3,238 |
| devel against verify/runtime-both (with the fix) | 1,206 | 36,366 | 0 | 0 of 3,238 |
| mb against devel (check of the check) | 1,206 | 35,160 common | 0 common values differ | 0 of 3,238 |

Rows and values are summed over the three sets (402 rows each). Check of the check: mb against devel differs only by
the keys that devel adds for F (`lm_obj` per query, `obj` in the map statistics, present on one side only); every
common value is equal. So the comparison sees added outputs. The engine branch with `lm_counts` on gives the same
set of debug keys as mb.

Front-end path proof (counters in `branch_eq.py`): default run of exp/runtime-frontend: GPU corner step called for
every one of the 3,238 extractions (KITTI 972, NCLT 1,140, MulRan 1,126), host corner step 0 times. Forced host path
(`--variant fallback`: self-check result forced to False, `objects_topview` with its processor objects): GPU corner
step 0 times, host corner step 6,630 calls. Both give the landmarks of mb bit for bit.

First attempt of the fallback run failed (exit 1): my script had set the GPU detector of the car front-end to None.
Fixed in the script (only `objects_topview` loses its GPU objects); the run in the table is the corrected one.

## 5. Combined branch verify/runtime-both

- From `devel` 218567c7: the 7 commits of exp/runtime-engine, then the 4 commits of exp/runtime-frontend, cherry-
  picked (worktree `.claude/worktrees/verify-runtime-both`). Text conflicts: `docs/boreas_log.md` twice (both sides
  append an entry; both kept). `docs/README.md` and every source file merged without a conflict.
- **Semantic conflict found by reading** (no text conflict): in `LmGrid.assign` the engine branch adds the scratch
  table of the O(n) one-to-one step as `td = cp.full((npo << tb,), -1, cp.int64)`. In `devel`, `td` already holds
  the query types, and the counts path of the third test F reads `c3_obj = count_nonzero(hit & (td == 0)[None, :])`.
  After the merge `td` is the scratch table of length npo * 2^tb, so the expression has the wrong shape. The engine
  branch turns `lm_counts` on, so this path runs for every test-2 query: every query of the final design would stop
  with an error (or, if the lengths ever matched, count with the wrong array). Fix: commit dc3fcd3b renames the
  scratch table to `tdist`. **The unfixed state (0f390951) was not run**; the failure is from reading the code.
- With the fix: tests, regression and equality as in sections 3 and 4.
- Test suite of the combined branch (interpreter of the main checkout, `PYTHONPATH` of the worktree): 531 passed,
  8 skipped (section 9).
- The branch is kept for the main session; not pushed, not merged into `devel`.

## 6. Changed constants, options and config values

exp/runtime-engine (`configs/lidar_benchmarks/unified.toml`, sections `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car`):
four options of `ours_gpu` turned on. They existed before (docs/runtime_cuda.md section 10) and were off:

| option | what it does |
|---|---|
| `regroup_f32` | regroup: a float32 distance test first; the float64 test only for points the float32 bound does not exclude |
| `fit_once` | the keys of both vote grids from one fit per candidate (was two fits); with this branch the member step also reads these keys (`s2_members_r`) |
| `lm_counts` | test 2: the counts within 0.3 m per pose taken on the GPU; only the counts go to the host |
| `views_one_wait` | accumulated query: the triple counts of all views come to the host with one wait (was one per view) |

Source changes: no value, threshold or rule changed. New: the fixed size `S2_CHOOSE_MAX = 256` of `s2_choose`
(shared-memory arrays; an assert in `kernels_scale.choose` stops a larger input), hash-table sizes of the unique-match
scratch tables (2^tb slots, tb = max(6, bit length of 2n - 1)), `lmrules.poses` builds float64 arrays (the caller
converts to float64 anyway). The O(n) unique-match tables compare non-negative doubles as unsigned bits; equal to the
pairwise test for non-negative, non-NaN distances (the distances are such).

exp/runtime-frontend: no config change. New option `gpu_objects` of `objects_topview` (default True; not part of the
cache key), attributes `host_corners` and `serial_corners` of `FrontendCuda` (off). `objects_topview` now runs its
objects on the GPU when the object parameter **names** are known to `FrontendCuda`; the check is on names, not on
values (a value the GPU detector does not support would not be caught here; the final design uses supported values).

exp/pose-refine: option `pose_refine` of `ours_gpu`, off by default and stored only when set. With it off, `_refine`
returns the estimate unchanged; no other file outside its new files changes (`methods/ours_gpu.py` only).
`src/ellipse_recog/landmarks/planes.py` is identical to `devel` and to the merge-base (`git diff devel exp/pose-refine
-- src/ellipse_recog/landmarks/planes.py`: empty).

## 7. Front-end self-check (topview_exact.matches_opencv)

- What it compares: the Harris response (after blur and division by the ideal corner) of the GPU kernels against
  the installed OpenCV, bit for bit, on 12 synthetic binary images (walls and random pixels), sizes 16 x 16 to about
  301 x 300, rows of compact stride. Once per process and parameter set.
- What it does not cover: the peak step (GPU `tx_peaks`), the padded row stride of the real band images (the first
  kernel reads `ss = S`), images larger than 301 pixels (real images about 550 x 550), OpenCV thread counts set after
  the check. It can pass while real scans differ in these parts.
- What closes the gap: the comparison on real scans. 3,238 scans of KITTI, NCLT and MulRan (sets not used by the
  authors) through the GPU path give the landmarks of mb bit for bit (section 4).
- Not reachable on real data: NaN (binary images), empty images (bands with fewer than 3 points are skipped on both
  paths), images below 16 pixels (`supported` sends them to OpenCV). More than 65,536 peaks raise an error.

## 8. Odometry variant ds0.5_it30_sk3c (exp/runtime-engine, not wired in)

- Causal: yes. `odo_var.causal_rel`: a scan between two registered scans gets the last registered motion scaled by
  its own time step (time stamps of scans up to itself); the next registered scan b closes the gap with the
  registration b to a (scans up to b). No pose uses a later scan. The first guess of each registration is the last
  registered motion scaled by the time ratio (earlier scans only).
- Frozen before the locked run: `odo_choice.json` committed in 51274222 at 07:42:08. The locked outputs on the T9
  (`runtime_engine/odo_locked/`) start at 07:52; no file before 07:52 names a drive of the locked loop 2024-12-04
  11:56-12:34 (development runs: short road 14:34-15:24 and the 4 Glen Shields development drives).
- Relation to repair A (devel `lc.StepGuess`): the same guess rule (last motion with a time step above 1e-3 s,
  scaled by the ratio of the reference-time steps), the same GICP settings (maximum correspondence 1.0 m, 30
  iterations, 20 neighbours). Different: voxel 0.5 m instead of 0.25 m, every third scan registered against the
  previous registered scan, the scans in between extrapolated. It is a different odometry, not repair A.

## 9. Timing and tests

Timing documents (read, not repeated):
- exp/runtime-engine: before and after with the same script (`timing.sh`), the same 300 queries per set, 3 threads,
  exclusive GPU lock. Loads at the holds: night 18 and 21 (before) against 15 (after); morning 4.7 rising to 19.9
  (before) against 21.5 (after). The holds are minutes apart, so load differs between before and after.
- exp/runtime-frontend: before (package of 8d87568e) and after in the same exclusive hold per set, back to back, the
  same 200 queries, 3 threads; load 8.5-10.5 (full chain); profile holds at 08:23-08:45.

Own short timing (`scripts/proof/branch_time.sh`): devel 218567c7 against verify/runtime-both, the same 200 KITTI 13
queries (scans in memory, 20 warm-up queries first), whole `localize` call including the live front-end, 3 threads,
one exclusive GPU lock hold 15:01:12-15:01:19, load average 11.4 of 16 (other agents' jobs on the processor; GPU idle
at 0 % before the hold). Median / 90 % value, ms per query:

| code | whole query | front-end (median) |
|---|---:|---:|
| devel | 9.19 / 9.95 | 3.83 |
| verify/runtime-both | 4.95 / 5.33 | 1.54 |

One hold under load: the ratio (about 1.9 times) is an order of size, not a clean figure.

Test suite of verify/runtime-both (with the fix): 539 tests, 531 passed, 8 skipped, exit code 0
(`data/work/proof_branches/pytest_both.txt`, 14:58-15:01).

## 10. Not verified

- Clean run times (shared machine); the speed-up factors of the documents are not re-measured (one short timing
  under load only, section 9).
- The pose-refine study itself (variants, locked KITTI run, error budget): only that the option off changes nothing.
- The locked Road Trip result of the odometry variant (5,149 found): only causality and the freeze time.
- The unfixed combined state 0f390951 (not run).
- Behaviour with other OpenCV builds or GPUs (the self-check is the only guard there).

## 11. Reproduce

- Scans: `scripts/proof/scan_mirror.py OUT COPY` (local copies of the scans read; the NAS gave one scan in 1-4 s);
  set `KITTI_ROOT`, `NCLT_ROOT`, `MULRAN_ROOT` to `OUT/<data>`.
- Runs: `scripts/proof/branches_chain.sh reg|eq1|eq2`; comparisons: `regress.py compare A B` (in
  `data/work/cleanup/`), `scripts/proof/branch_eq.py compare DIR_A DIR_B`.
- Worktrees: `.claude/worktrees/verify-mb` (8d87568e), `verify-devel` (218567c7), `verify-runtime-both`.
- Logs and comparison outputs: `data/work/proof_branches/` (`compare_*.txt`, `eqcmp_*.txt`, `pytest_both.txt`).

## 12. 2026-12-29: series replayed on devel cb42d3f9, checks repeated

User decision of 2026-12-29: speed-ups with the same answers go into `devel`; only the fastest numbers are reported.

- **Replay.** Branch `merge/runtime` from `devel` cb42d3f9: the 12 commits of `verify/runtime-both`
  (218567c7..dc3fcd3b) cherry-picked in order, messages kept, no merge commit. Text conflicts: `docs/boreas_log.md`
  twice (the two run-time entries of 2026-12-25); both sides kept, the two entries placed after the other entries of
  2026-12-25 (date order). Every source and config file merged without a conflict. `git diff 218567c7 dc3fcd3b -- src
  configs` equals `git diff cb42d3f9 fd02eedd -- src configs` byte for byte, so the source changes are the verified
  ones; the only source change of `devel` since 218567c7 (`core/map_statistics.py`) is not touched by the series.
- **Tests** (interpreter of the main checkout, `PYTHONPATH` = the worktree's `src`): 559 tests, 552 passed, 7
  skipped, exit code 0.
- **Regression** (`regress.py run`, tags `mr29_devel`, `mr29_mr`; scans from a fresh local mirror):

| comparison | rows | rows that differ | largest numeric difference |
|---|---:|---:|---:|
| devel cb42d3f9 against merge/runtime fd02eedd | 1,382 | 0 | 0 |

- **Equality on new data** (`branch_eq.py`, sets kitti00, nclt0204, dcc02; empty landmark cache per run):

| comparison | rows | values compared | rows that differ | landmark files that differ |
|---|---:|---:|---:|---:|
| devel against merge/runtime (GPU corner step) | 1,206 | 36,366 | 0 | 0 of 3,238 (1,008,859 landmarks) |
| devel against merge/runtime, forced host path (`--variant fallback`) | 1,206 | 36,366 | 0 | 0 of 3,238 |

  Path counters: default run GPU corner step 3,238 calls, host 0; fallback run GPU 0, host 6,630.
- **Third test F**: covered by the equality sets. All 1,200 query rows carry `dbg.lm_obj` (the object count of F,
  non-empty in every row) and the map statistics carry `obj`; both equal bit for bit. The regression rows hold no F
  value (section 3).
- **Repair A**: the series changes no file of `scripts/lidar_benchmarks`, `scripts/odo_fix` or `scripts/boreas`
  (`git diff cb42d3f9 HEAD` on them is empty), so `lc.StepGuess` is the code of `devel`; the accumulated queries of
  both checks read the stored odometry files, as before.
- **Timing** (quiet machine, load 2.3-3.4 of 16, exclusive GPU lock, RTX 5090, 3 threads): docs/runtime_engine.md
  section 5.3 (engine and decision per stage, single and accumulated, k13 / 100 km / NCLT) and docs/runtime_frontend.md
  section 5.1 (full chain and front-end). Full chain per single-scan query, median: KITTI 13 7.89 -> 4.30 ms, 100 km
  map 10.47 -> 6.64 ms, NCLT 39.70 -> 5.10 ms; answers in the timing runs equal (200 / 200 and 300 / 300 per run).
- **Frozen held-out paths** changed by the series (`scripts/proof/heldout_frozen_paths.txt`, not edited here):
  `configs/lidar_benchmarks/unified.toml` and 13 files under `src/ellipse_recog` (core/lmrules.py, gpu/backend_tri.py,
  gpu/cuda/scale.cu, gpu/cuda/triples.cu, gpu/kernels.py, gpu/kernels_scale.py, gpu/kernels_tri.py,
  gpu/lmrule_kernels.py, gpu/lookup_inplace.py, landmarks/frontend_cuda.py, landmarks/objects_topview.py,
  landmarks/topview_exact.py, methods/ours_gpu.py). The freeze must be renewed before `devel` moves.
- Outputs: `/media/leonard/T9/ellipse-recog/merge_runtime_20261229/` (`logs/`, `eq/`, `profile/`, `rtf/`,
  `odo_time/`); regression rows `data/work/cleanup/mr29_*` (main checkout).
- Reproduce: `scripts/proof/merge_rt_eq.sh` (mirror, tests, regression, equality), `scripts/proof/merge_rt_time.sh`
  (timing; the odometry step runs `odo_var.py` through `merge_rt_odo.py`, which imports the current `lc` first: the
  Road Trip loader of `odo_var.py` puts the older `lc` of the boreas-night worktree on the path),
  `scripts/proof/merge_rt_tables.py` (median / 95 % tables).
