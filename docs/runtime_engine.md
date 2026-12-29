# Run time after the front-end: engine, decision and odometry (2026-12-25)

Branch `exp/runtime-engine` (from `devel` 8d87568e). Question: how much of the run time after the landmark
extraction of the final LiDAR design can go away on the workstation without changing its answers, and how much
cheaper can the odometry of the accumulated query get at the same window quality? The front-end is not touched (agent
`exp/runtime-frontend`). Hardware: AMD Ryzen 7 9800X3D (8 cores, 16 threads), NVIDIA RTX 5090, 3 processor threads
per job.

## Result

- **Engine and decision, same answers: 1.75-2.1 times faster.** Wall time per query after the front-end (median, 300
  queries, exclusive GPU lock, morning holds, section 5.2): single scan 4.37 -> 2.50 ms (KITTI 13, own map), 8.90 ->
  4.74 ms (100 km joint map), 6.80 -> 3.36 ms (NCLT); accumulated query 9.18 -> 5.07, 23.56 -> 11.72, 18.61 -> 8.93 ms.
  The night holds (load 15-30, section 5.1) give the same ratios (1.7-2.0). Re-measured on 2026-12-29 on `devel`
  cb42d3f9 with the series replayed (`merge/runtime`, quiet machine, section 5.3): single scan 4.36 -> 2.56 ms (k13),
  8.84 -> 4.77 ms (100 km), 6.33 -> 3.39 ms (NCLT); accumulated 9.22 -> 5.07, 23.08 -> 11.63, 18.29 -> 8.96 ms.
- **Same answers.** Regression of the final design (`data/work/cleanup/regress.py`, code c236c30d against tag t5):
  1,382 rows (KITTI 422, NCLT 422, forest 538), **0 rows differ**, largest numeric difference 0. Beside it, all stored
  values of 300 queries x 3 sets x (single, accumulated) equal those of the unchanged engine (`same.py`: 0
  differences in each of the 6 runs).
- **Odometry: 3.4-11 times cheaper, fewer bad windows** on every development set. Chosen variant `ds0.5_it30_sk3c`
  (voxel 0.5 m, every third scan registered, the scans between extrapolated from the past). Bad windows: short road
  100 -> 18 of 1,682, NCLT 134 -> 82 of 384, Glen Shields 0 -> 0 of 965, KITTI 09 0 -> 0 of 157. Locked check on the
  loop 2024-12-04 (7,627 queries): found 5,142 -> 5,149, near 26 -> 0, wrong 0 -> 0, no answer 2,459 -> 2,478;
  bad windows 58 -> 0 (section 6.4). 3 threads: 45.9 -> 8.7 ms per scan (section 6.3).
- Largest remaining costs: the key lookup, the float64 fits of the vote and the regroup (section 8).

## 1. Terms

- **Final design**: docs/map_null.md sections 13 (single scan, `ours_uf`) and 15 (accumulated query, `ours_ufa`);
  config `ours_uf_car` / `ours_uf_nclt` in configs/lidar_benchmarks/unified.toml; code map docs/code_map.md.
- **Engine stages** (CUDA events between the stage marks of `gpu/backend_tri.py`): `pool` query triples; `desc`
  descriptors; `lookup` key lookup (read cap 256 per sub-cell); `fit_vote` 4-DoF fit of every candidate and its bin
  keys in two vote grids; `vote` choice of the 50 bins; `pool_pairs` pooled pairs of the members of the chosen bins;
  `pooled_fit` pooled 6-DoF fit per group; `regroup` all candidates against the group poses; `group` counts and final
  fit per group; `transfer` results to the host. **engine (batch)** = all of them.
- **Decision**: `vote_decide` = vote decision of the engine (`decide_nfa` with its shift counts; its values log10_nfa
  and count_far are stored for analysis only). `lmrule` = count check (test 2: count within 0.3 m against 8 moved
  poses, pick, lead) and the decision from the map (tail probabilities of count and lead, level 1e-3).
- **Accumulated query**: the query scan plus one earlier scan every 10 m of odometry path back to 60 m, moved into
  the query frame by scan-to-scan GICP odometry. Its wall time contains the join (choice of the window scans, moving
  and joining their landmark sets); the odometry itself runs once per scan beside it (section 6).
- **Wall time**: host clock around one query call, landmarks in memory (no front-end). Per query the median of 3
  timed runs after a warm-up run; then median and 90 % value over the 300 queries.
- **Sets** (the queries of the regression): `k13` = KITTI 13 against its own map; `k13j100` = the same queries
  against the 100 km joint map of docs/key_ablation.md; `n0526` = NCLT 2012-05-26 against the map of the regression
  (`ours_u_nclt_own_nclt0204`, map drive 2012-01-15). 300 queries each, development data only.
- **Same answers**: every stored value of a query equal: pose, score, count, top group, test-2 scores, pick, lead,
  log10_nfa, count_far.
- **Bad window**: an earlier scan of the window more than 2 m off its true place relative to the query scan (truth
  on the evaluator side only); one window every 10 scans. **Path error**: |odometry path - true path| from the query
  scan to the oldest window scan; median over the windows (over the drives' medians for a set of drives).
- **Found / near / wrong**: answer within 2 m and 5 deg of the truth / within 15 m / more than 15 m. **No answer**:
  the decision refused.

## 2. Set-up of the measurements

- `scripts/runtime_engine/engine_prof.py`: `time` (wall and stage times), `prof` (torch profiler per kernel),
  `cprof` (host profile). It reads the landmarks of every query and window scan from the landmark cache of the main
  checkout and never a scan (the NAS read one KITTI scan in about 4 s tonight). Rows:
  `/media/leonard/T9/ellipse-recog/runtime_engine/profile/<set>/<tag>[_acc].jsonl`.
- **Before** = the code of `devel` 8d87568e (a `git archive` copy) with the same `engine_prof.py`.
- `scripts/runtime_engine/timing.sh`: one exclusive GPU lock per call (1-2.5 minutes each; 11 holds, 17 minutes in
  total). The GPU had no other job during a hold (0-1 % use at the start). The processor did: the load average at the
  start of each hold is given with every table (16 threads; part of the load is NAS threads in D state, see the memory
  note on the load offset).
- `scripts/runtime_engine/same.py`: compares every stored value of two runs.
- Regression: `scripts/runtime_engine/regress.sh` (regress.py of the main checkout with this worktree as `--repo`,
  then `compare t5`). It read local copies of the 1,618 scans it needs (`scan_mirror.py`), not the NAS.

## 3. Profile before the changes

Night hold 01:47 (load 18-25), code of `devel`; full table in section 5.1 (columns "before"). Torch profiler, k13,
30 accumulated queries, shared GPU (per query): GPU busy 11.4 ms; `group_solve3` 3.24 ms, `s2_regroup` 3.0 ms,
`ip_count` 1.3 ms, `lm_unique` 0.67 ms, `shift_counts` 0.65 ms, `group_pool` 0.48 ms, `s2_bins` 2 x 0.21 ms,
`ip_write` 0.34 ms, `s2_choose` 0.26 ms. About 134 kernel launches, 43 memsets, 17 copies and 10 host waits per
single-scan query. Host profile: the `.cpu()` waits (2.5 ms per query, the GPU work behind them), two memory
statistics calls of 111 us, a stream test per launch (4 us), `np.r_` in `lmrules.poses`, one copy from pageable host
memory with a wait in the lookup.

Findings that set the order of work: (1) the four speed options of docs/runtime_cuda.md section 10 that give the
same answers were off in the final-design config; (2) `group_solve3`, `shift_counts` and `lm_unique` test the unique
matches with an O(n^2) loop per block, which dominates with the accumulated query (several thousand query objects);
(3) the pooled pairs are searched again in `group_pool` and `group_solve3` for every (group, query object);
(4) `s2_choose` runs in one thread; (5) `s2_members` fits every candidate a second time.

## 4. Changes (each with the same answers)

| id | change | files | proof of same answers | gain |
|---|---|---|---|---|
| E1 | options `regroup_f32`, `fit_once`, `lm_counts`, `views_one_wait` on in `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car` (docs/runtime_cuda.md section 10; `lmrule_only` stays off, it drops log10_nfa / count_far) | configs/lidar_benchmarks/unified.toml | same.py 0 differences (before_opts, 4 runs) | wall k13j100 9.73 -> 7.42 (single), 25.02 -> 17.12 ms (acc); k13 4.85 -> 4.68, 10.79 -> 9.75 ms |
| E1h | host: one memory-statistics call (11 instead of 111 us); stream test with the raw call (0.2 instead of 4 us per launch); lookup info filled on the GPU (no pageable copy, no wait); `lmrules.poses` without `np.c_` / `np.r_` (bit-identical, checked for n = 1, 5, 50) | methods/ours_gpu.py, gpu/kernels.py, gpu/kernels_tri.py, gpu/kernels_scale.py, gpu/lookup_inplace.py, core/lmrules.py | same.py; tests | about 0.3 ms per query on the host |
| E2 | `pool_pick`: one pass over the pooled-pair table writes the kept pair of every (group, query object); `group_pool` and `group_solve3` read it instead of searching the table again | gpu/cuda/triples.cu, gpu/kernels_tri.py | same.py, regression | profiler k13 acc (shared GPU): group_pool 0.48 -> 0.13 ms; group_solve3 3.24 -> 0.91 ms together with E3 and the options |
| E3 | `s2_choose` on one warp, top bins and keys first read into shared memory, conflict test spread over the lanes (`__any_sync`) | gpu/cuda/scale.cu, gpu/kernels_scale.py | same.py, regression | 0.26 -> 0.06 ms per query |
| E4 | `s2_bins2` writes the two bin keys of every candidate (before the twin test); `s2_members_r` reads them instead of a second float64 fit | gpu/cuda/scale.cu, gpu/kernels_scale.py, gpu/backend_tri.py | same.py 0 differences (4 runs), regression | stage pool_pairs k13j100 acc 1.00 -> 0.09 ms; wall 14.29 -> 12.67 ms |
| E5 | unique matches in O(n): the smallest packed key per map object in a scratch hash table per block (atomicCAS / atomicMin); a query object wins when its key is that minimum (keys are unique per query object, so the same winners); `lm_unique` with three atomicMin passes (distance bits, then index among the minimum distance) | gpu/cuda/triples.cu, gpu/kernels_tri.py, gpu/lmrule_kernels.py | same.py 0 differences (after1, 6 runs), regression | not timed alone in a hold. Profiler, shared GPU: group_solve3 3.24 ms (k13 acc, before), 0.40 ms and shift_counts 0.23 ms (k13j100 acc, after E5); lm_unique no longer among the 30 largest kernels |

The CUDA facts used were checked against the CUDA C++ Programming Guide (warp vote functions `__any_sync` /
`__ballot_sync` with a full mask, `__syncwarp`; 64-bit `atomicMin` on unsigned long long; `atomicCAS` on int).
The whole test suite passes on the final code (`pytest -q`, exit 0, 8 skipped). Every kernel change was followed by the tests `test_gpu_triples.py`, `test_gpu_scale.py`, `test_lmrules.py` (39
passed) and a same-answer run; the regression ran on the final code (c236c30d).

Split of the gain (wall median, ms; night holds at different loads, so only the order of size is meaningful):

| code | k13 single | k13 acc | k13j100 single | k13j100 acc | load at start |
|---|---:|---:|---:|---:|---:|
| before (devel) | 4.85 | 10.79 | 9.73 | 25.02 | 18 |
| before + E1 options | 4.68 | 9.75 | 7.42 | 17.12 | 22 |
| E1h + E2 + E3 + E5, options off | 3.41 | 7.49 | 8.31 | 21.92 | 16 |
| E1-E3 + E5 | 2.97 | 6.67 | 5.80 | 14.29 | 15 |
| E1-E5 (final) | 2.81 | 5.66 | 5.17 | 12.67 | 15 |

## 5. Before against after

### 5.1 Night holds (load average 15-30 of 16 threads)

Before: holds 01:47 and 01:58 (load 18 and 21); after: hold 02:58 (load 15). Same 300 queries per set. ms, median /
90 % value.

single scan (ms, median / 90 %; before -> after)

| stage | k13 before | k13 after | k13j100 before | k13j100 after | n0526 before | n0526 after |
|---|---:|---:|---:|---:|---:|---:|
| pool | 0.14 / 0.17 | 0.12 / 0.14 | 0.17 / 0.20 | 0.13 / 0.15 | 0.17 / 0.20 | 0.13 / 0.15 |
| desc | 0.03 / 0.03 | 0.02 / 0.03 | 0.03 / 0.03 | 0.02 / 0.03 | 0.03 / 0.03 | 0.03 / 0.03 |
| lookup | 0.50 / 0.57 | 0.47 / 0.54 | 1.34 / 2.07 | 1.31 / 2.04 | 0.72 / 0.87 | 0.69 / 0.80 |
| fit_vote | 0.44 / 0.61 | 0.34 / 0.45 | 1.33 / 1.63 | 0.87 / 1.05 | 0.92 / 1.37 | 0.63 / 0.89 |
| vote | 0.48 / 0.54 | 0.26 / 0.29 | 0.63 / 0.66 | 0.42 / 0.44 | 0.56 / 0.62 | 0.32 / 0.37 |
| pool_pairs | 0.07 / 0.12 | 0.03 / 0.06 | 0.34 / 0.43 | 0.05 / 0.05 | 0.21 / 0.33 | 0.04 / 0.06 |
| pooled_fit | 0.46 / 0.50 | 0.14 / 0.17 | 0.43 / 0.48 | 0.08 / 0.15 | 0.43 / 0.46 | 0.10 / 0.13 |
| regroup | 0.37 / 0.83 | 0.13 / 0.24 | 2.59 / 3.23 | 0.61 / 0.76 | 1.61 / 2.49 | 0.40 / 0.60 |
| group | 0.60 / 0.65 | 0.22 / 0.26 | 0.61 / 0.68 | 0.22 / 0.27 | 0.54 / 0.60 | 0.18 / 0.22 |
| transfer | 0.06 / 0.08 | 0.05 / 0.07 | 0.08 / 0.10 | 0.06 / 0.07 | 0.07 / 0.09 | 0.05 / 0.06 |
| **engine (batch)** | 3.18 / 3.98 | 1.80 / 2.12 | 7.57 / 9.35 | 3.83 / 4.89 | 5.30 / 7.17 | 2.61 / 3.21 |
| vote_decide | 0.33 / 0.42 | 0.25 / 0.32 | 0.43 / 0.56 | 0.32 / 0.41 | 0.38 / 0.49 | 0.27 / 0.33 |
| lmrule | 0.88 / 1.04 | 0.41 / 0.51 | 1.19 / 1.37 | 0.65 / 0.80 | 1.03 / 1.20 | 0.55 / 0.64 |
| **wall** | 4.85 / 5.64 | 2.81 / 3.17 | 9.73 / 11.58 | 5.17 / 6.25 | 7.34 / 9.56 | 3.81 / 4.49 |

accumulated query (ms, median / 90 %; before -> after)

| stage | k13 before | k13 after | k13j100 before | k13j100 after | n0526 before | n0526 after |
|---|---:|---:|---:|---:|---:|---:|
| pool | 0.77 / 0.90 | 0.46 / 0.60 | 0.83 / 0.95 | 0.63 / 0.70 | 0.83 / 0.95 | 0.60 / 0.67 |
| desc | 0.04 / 0.04 | 0.03 / 0.04 | 0.04 / 0.04 | 0.04 / 0.04 | 0.04 / 0.04 | 0.04 / 0.04 |
| lookup | 1.75 / 1.93 | 1.70 / 1.85 | 3.86 / 5.70 | 3.81 / 5.68 | 2.37 / 2.53 | 2.31 / 2.49 |
| fit_vote | 0.73 / 1.19 | 0.50 / 0.77 | 4.11 / 4.17 | 2.79 / 2.82 | 3.50 / 4.05 | 2.30 / 2.75 |
| vote | 0.53 / 0.58 | 0.29 / 0.32 | 0.69 / 0.72 | 0.48 / 0.50 | 0.67 / 0.71 | 0.45 / 0.47 |
| pool_pairs | 0.14 / 0.27 | 0.03 / 0.06 | 1.00 / 1.01 | 0.09 / 0.09 | 0.88 / 0.99 | 0.08 / 0.09 |
| pooled_fit | 0.48 / 0.51 | 0.15 / 0.17 | 0.47 / 0.50 | 0.13 / 0.15 | 0.45 / 0.48 | 0.10 / 0.13 |
| regroup | 1.00 / 2.18 | 0.27 / 0.55 | 8.08 / 8.41 | 1.83 / 1.91 | 6.95 / 8.33 | 1.62 / 1.94 |
| group | 1.05 / 1.33 | 0.31 / 0.35 | 1.12 / 1.50 | 0.39 / 0.48 | 0.82 / 0.96 | 0.29 / 0.35 |
| transfer | 0.14 / 0.19 | 0.12 / 0.14 | 0.22 / 0.29 | 0.14 / 0.17 | 0.16 / 0.22 | 0.10 / 0.12 |
| **engine (batch)** | 6.70 / 8.70 | 3.95 / 4.59 | 20.51 / 22.25 | 10.29 / 12.32 | 16.85 / 18.75 | 7.93 / 8.79 |
| vote_decide | 1.04 / 1.32 | 0.40 / 0.54 | 1.28 / 1.63 | 0.63 / 0.77 | 0.80 / 1.03 | 0.44 / 0.60 |
| lmrule | 1.88 / 2.30 | 0.57 / 0.75 | 2.05 / 2.53 | 0.86 / 1.00 | 1.43 / 1.80 | 0.69 / 0.84 |
| **wall** | 10.79 / 12.74 | 5.66 / 6.43 | 25.02 / 26.70 | 12.67 / 14.86 | 20.13 / 22.04 | 9.92 / 10.86 |

### 5.2 Morning holds

Before: hold 07:40-07:43 (load average 4.7 at the start, 19.9 at the end: other agents' jobs and my causal odometry
evaluation started during it). After: hold 07:59-08:01 (load 21.5 at the start; my 3-thread odometry timing ran
in its first minute). The after hold ran under the higher load, so its gain is, if anything, understated. Same 300
queries; both runs give the same answers as the night runs (same.py: 0 differences in all 12 runs). ms, median / 90 %
value.

single scan (ms, median / 90 %; before_idle -> after_idle)

| stage | k13 before | k13 after | k13j100 before | k13j100 after | n0526 before | n0526 after |
|---|---:|---:|---:|---:|---:|---:|
| pool | 0.12 / 0.13 | 0.10 / 0.11 | 0.12 / 0.13 | 0.10 / 0.11 | 0.12 / 0.27 | 0.10 / 0.11 |
| desc | 0.02 / 0.02 | 0.02 / 0.02 | 0.02 / 0.02 | 0.02 / 0.02 | 0.02 / 0.02 | 0.02 / 0.02 |
| lookup | 0.48 / 0.55 | 0.46 / 0.52 | 1.31 / 2.02 | 1.28 / 2.01 | 0.72 / 0.92 | 0.66 / 0.78 |
| fit_vote | 0.42 / 0.59 | 0.32 / 0.42 | 1.28 / 1.58 | 0.85 / 1.02 | 0.97 / 1.41 | 0.59 / 0.84 |
| vote | 0.43 / 0.48 | 0.23 / 0.26 | 0.61 / 0.64 | 0.40 / 0.42 | 0.52 / 0.57 | 0.32 / 0.35 |
| pool_pairs | 0.07 / 0.12 | 0.02 / 0.03 | 0.34 / 0.43 | 0.05 / 0.05 | 0.22 / 0.33 | 0.03 / 0.05 |
| pooled_fit | 0.46 / 0.50 | 0.13 / 0.15 | 0.43 / 0.48 | 0.08 / 0.15 | 0.43 / 0.46 | 0.08 / 0.10 |
| regroup | 0.37 / 0.83 | 0.13 / 0.24 | 2.59 / 3.23 | 0.61 / 0.76 | 1.69 / 2.59 | 0.40 / 0.60 |
| group | 0.60 / 0.65 | 0.21 / 0.26 | 0.61 / 0.68 | 0.22 / 0.26 | 0.54 / 0.61 | 0.18 / 0.22 |
| transfer | 0.05 / 0.06 | 0.04 / 0.05 | 0.06 / 0.07 | 0.05 / 0.06 | 0.05 / 0.06 | 0.04 / 0.04 |
| **engine (batch)** | 3.08 / 3.83 | 1.68 / 1.97 | 7.39 / 9.17 | 3.69 / 4.73 | 5.42 / 6.96 | 2.44 / 3.04 |
| vote_decide | 0.27 / 0.36 | 0.21 / 0.29 | 0.31 / 0.39 | 0.25 / 0.31 | 0.28 / 0.57 | 0.21 / 0.26 |
| lmrule | 0.69 / 0.81 | 0.36 / 0.44 | 0.88 / 1.00 | 0.56 / 0.64 | 0.77 / 0.95 | 0.47 / 0.53 |
| **wall** | 4.37 / 5.11 | 2.50 / 2.78 | 8.90 / 10.58 | 4.74 / 5.73 | 6.80 / 8.57 | 3.36 / 3.97 |

accumulated query (ms, median / 90 %; before_idle -> after_idle)

| stage | k13 before | k13 after | k13j100 before | k13j100 after | n0526 before | n0526 after |
|---|---:|---:|---:|---:|---:|---:|
| pool | 0.51 / 0.53 | 0.40 / 0.41 | 0.55 / 0.70 | 0.41 / 0.45 | 0.56 / 0.65 | 0.40 / 0.42 |
| desc | 0.03 / 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0.03 / 0.03 | 0.03 / 0.03 |
| lookup | 1.70 / 1.87 | 1.67 / 1.83 | 3.83 / 5.62 | 3.79 / 5.61 | 2.33 / 2.50 | 2.28 / 2.46 |
| fit_vote | 0.68 / 1.14 | 0.48 / 0.76 | 4.07 / 4.12 | 2.76 / 2.79 | 3.46 / 4.07 | 2.29 / 2.73 |
| vote | 0.47 / 0.51 | 0.26 / 0.30 | 0.68 / 0.70 | 0.48 / 0.49 | 0.65 / 0.69 | 0.42 / 0.44 |
| pool_pairs | 0.15 / 0.27 | 0.03 / 0.04 | 1.01 / 1.01 | 0.09 / 0.09 | 0.88 / 0.99 | 0.09 / 0.09 |
| pooled_fit | 0.48 / 0.51 | 0.13 / 0.15 | 0.47 / 0.50 | 0.13 / 0.15 | 0.45 / 0.48 | 0.10 / 0.13 |
| regroup | 1.00 / 2.18 | 0.27 / 0.55 | 8.08 / 8.42 | 1.83 / 1.91 | 6.97 / 8.41 | 1.61 / 1.94 |
| group | 1.05 / 1.33 | 0.31 / 0.35 | 1.13 / 1.50 | 0.39 / 0.48 | 0.82 / 0.96 | 0.29 / 0.35 |
| transfer | 0.10 / 0.12 | 0.09 / 0.11 | 0.13 / 0.19 | 0.10 / 0.12 | 0.09 / 0.12 | 0.07 / 0.08 |
| **engine (batch)** | 6.22 / 8.10 | 3.70 / 4.41 | 20.01 / 21.87 | 10.03 / 11.80 | 16.36 / 18.49 | 7.62 / 8.49 |
| vote_decide | 0.83 / 1.14 | 0.34 / 0.43 | 1.03 / 1.36 | 0.47 / 0.56 | 0.60 / 0.80 | 0.32 / 0.42 |
| lmrule | 1.43 / 1.85 | 0.48 / 0.61 | 1.72 / 2.16 | 0.69 / 0.79 | 1.15 / 1.43 | 0.52 / 0.65 |
| **wall** | 9.18 / 10.73 | 5.07 / 5.71 | 23.56 / 25.56 | 11.72 / 13.51 | 18.61 / 20.91 | 8.93 / 9.79 |

### 5.3 Re-measured on 2026-12-29: devel cb42d3f9 against merge/runtime

The series replayed on `devel` cb42d3f9 (branch `merge/runtime`, code of fd02eedd; with the third test F and repair A
of `devel`). Same script (`timing.sh`) and the same 300 queries per set, two exclusive GPU lock holds back to back
(devel 18:05:30-18:07:28, merge/runtime 18:07:28-18:08:35), load average 2.7-3.4 of 16 at the starts (quiet
processor), GPU idle before (0 %). NVIDIA RTX 5090, 3 threads. Maps: k13 509 keyframes, 29,722 landmarks; k13j100
(100 km) 43,982 keyframes, 2,433,593 landmarks; n0526 3,549 keyframes, 119,396 landmarks. Every stored value of
every query is equal between the two codes (300 / 300 in each of the 6 runs). ms, median / 95 % value (from the
stored per-query rows; the 90 % values of the log are not used here).

| part | k13 devel | k13 merge | k13j100 devel | k13j100 merge | n0526 devel | n0526 merge |
|---|---:|---:|---:|---:|---:|---:|
| single: lookup + vote (engine batch) | 3.03 / 4.10 | 1.68 / 2.10 | 7.33 / 9.54 | 3.71 / 5.09 | 5.04 / 7.67 | 2.42 / 3.43 |
| single: of it the key lookup | 0.48 / 0.56 | 0.46 / 0.55 | 1.30 / 2.33 | 1.29 / 2.29 | 0.67 / 0.85 | 0.65 / 0.83 |
| single: count check + decision (vote_decide + lmrule) | 0.98 / 1.24 | 0.63 / 0.83 | 1.20 / 1.44 | 0.85 / 1.03 | 0.98 / 1.13 | 0.73 / 0.81 |
| **single: wall after the front-end** | 4.36 / 5.35 | 2.56 / 2.97 | 8.84 / 11.07 | 4.77 / 6.22 | 6.33 / 8.92 | 3.39 / 4.42 |
| acc: lookup + vote (engine batch) | 6.21 / 8.58 | 3.71 / 4.64 | 19.81 / 22.18 | 10.01 / 12.60 | 16.15 / 18.38 | 7.62 / 8.49 |
| acc: of it the key lookup | 1.70 / 1.89 | 1.69 / 1.89 | 3.77 / 6.42 | 3.80 / 6.39 | 2.30 / 2.50 | 2.29 / 2.50 |
| acc: count check + decision | 2.29 / 3.20 | 0.84 / 1.11 | 2.58 / 3.56 | 1.16 / 1.32 | 1.62 / 2.21 | 0.86 / 1.18 |
| **acc: wall after the front-end** | 9.22 / 11.04 | 5.07 / 5.89 | 23.08 / 25.04 | 11.63 / 14.19 | 18.29 / 20.50 | 8.96 / 9.84 |

Ratios of the wall time: 1.70-1.89 (single), 1.82-2.04 (accumulated), the same as in section 5.2. The full chain
(front-end included) is in docs/runtime_frontend.md section 5.1. Odometry, 3 threads, same drive and 1,000 scans as
section 6.3, 18:11-18:14, load 2.4-4.6: repair A 44.1 ms per scan (27.2 preprocessing, 16.9 registration), every
third scan at 0.5 m (`ds0.5_it30_sk3`, the registrations of the chosen causal variant) 8.4 ms (5.1 + 3.4). The
chosen variant is still not wired into the producer of the rel files (section 10).

## 6. Odometry of the accumulated query

### 6.1 Variants

All variants use the repair A of docs/odo_fix.md (first guess = the last registered motion scaled by the time step
of the reference times). Name fields: `ds` voxel size (m) of the downsampling, `it` iteration limit, `nn`
neighbours of the covariance (20 when not given), `sk` register every k-th scan only. A variant with `sk` > 1 gives
the scans between two registered scans a pose at constant velocity. `sk..` (no `c`) interpolates with the next
registered scan, which lies in the future (not causal; listed for comparison); `sk..c` extrapolates from the last
registered motion and closes the gap at the next registered scan (causal, the same registrations and time).
`ds0.25_it30` = repair A itself (the reference).

The iteration limit has no effect: GICP stops after 2.5 iterations on average (probe on 200 scans), so no `it`
variant was run. A range cut at 50 m (`r50`) was faster (50 ms) but its median offset was worse in the probe; dropped.

### 6.2 Quality and time on the development sets

Code `scripts/runtime_engine/odo_var.py` (run, causal, report), chains `odo_dev.sh`, `odo_dev2.sh`, `odo_kitti09.sh`,
`odo_causal.sh`. Short road = 9 drives of 2024-12-04 14:34-15:24 (all scans); Glen Shields = the 4 development
drives, first 2,500 scans each; NCLT 2012-05-26 first 4,000 scans (as docs/odo_fix.md); KITTI 09 all scans. Repair A
on the Road Trip drives: the rel files stored by docs/odo_fix.md. Times: one thread per process, three to four such
processes at once on the saturated night machine; only the ratios between variants are meaningful (3-thread times
in section 6.3).

| variant | short road bad | NCLT bad | Glen bad | KITTI 09 bad | path error short / NCLT / Glen / KITTI (m) | ms per scan short / KITTI |
|---|---:|---:|---:|---:|---|---:|
| ds0.25_it30 (A) | 100 / 1682 (5.9 %) | 134 / 384 (34.9 %) | 0 / 965 | 0 / 157 | 0.121 / 1.99 / 0.093 / 0.144 | - / 99.3 |
| ds0.5_it30 | 123 (7.3 %) | 111 (28.9 %) | 0 | 0 | 0.158 / 2.74 / 0.154 / 0.210 | 129.0 / 35.5 |
| ds0.75_it30 | 227 (13.5 %) | 138 (35.9 %) | 0 | 1 | 0.238 / 2.70 / 0.240 / 0.392 | 80.5 / 21.6 |
| ds0.5_it30_nn10 | 67 (4.0 %) | 137 (35.7 %) | 0 | 0 | 0.154 / 2.58 / 0.113 / 0.149 | 98.4 / 27.6 |
| ds0.25_it30_sk2 | 15 (0.9 %) | 79 (20.6 %) | 0 | 0 | 0.054 / 0.89 / 0.064 / 0.120 | 134.4 / 29.4 |
| ds0.5_it30_sk2 | 23 (1.4 %) | 84 (21.9 %) | 0 | 0 | 0.077 / 1.08 / 0.105 / 0.209 | 64.3 / 17.6 |
| ds0.5_it30_sk3 | 17 (1.0 %) | 71 (18.5 %) | 0 | 0 | 0.073 / 0.66 / 0.090 / 0.159 | 48.4 / 9.1 |
| ds0.75_it30_sk2 | 108 (6.4 %) | 120 (31.2 %) | 0 | 0 | 0.120 / 1.57 / 0.154 / 0.347 | 41.6 / 10.9 |
| ds0.25_it30_sk2c | 15 (0.9 %) | 62 (16.1 %) | 0 | 0 | 0.063 / 2.61 / 0.082 / 0.123 | as sk2 |
| ds0.5_it30_sk2c | 23 (1.4 %) | 68 (17.7 %) | 0 | 0 | 0.091 / 3.04 / 0.127 / 0.208 | as sk2 |
| **ds0.5_it30_sk3c** | **18 (1.1 %)** | **82 (21.4 %)** | **0** | **0** | 0.111 / 1.81 / 0.138 / 0.156 | 48.4 / 9.1 |
| ds0.75_it30_sk2c | 110 (6.5 %) | 110 (28.6 %) | 0 | 0 | 0.130 / 3.55 / 0.175 / 0.350 | 41.6 / 10.9 |

Full table per set: `/media/leonard/T9/ellipse-recog/runtime_engine/odo/report.md`.

Why fewer registrations give fewer bad windows: with 0.1-0.2 s between scans the motion between two neighbouring
scans is short and the GICP error per step is about the same at any step length, so a chain of N steps collects N
step errors. Every third scan gives a third of the steps over the same 60 m window. The first guess (repair A) scales
with the time step, so the longer step does not make the start of GICP worse.

**Choice** (rule: the cheapest variant whose bad-window share is not above that of repair A in any development
set; frozen in `scripts/runtime_engine/odo_choice.json` at 2026-12-25 07:42, commit 51274222, before the locked
run): **`ds0.5_it30_sk3c`**. It is causal. Its median path error is lower than A on the short road and NCLT and
slightly higher on Glen Shields (0.138 against 0.093 m) and KITTI 09 (0.156 against 0.144 m); the rule is on bad
windows.

### 6.3 Time at 3 threads

`scripts/runtime_engine/odo_time.sh`: each variant alone, 3 threads, first 1,000 scans of the development drive
2024-12-04-14-34, 2026-12-25 07:58-08:00 (load average 22 of 16 threads from other agents' jobs; both variants
under the same load). Time per scan of the drive (preprocessing and registration; reading the scan file is not
counted, the robot receives every scan anyway).

| variant | preprocessing ms | registration ms | odometry ms per scan | bad windows (93 windows) |
|---|---:|---:|---:|---:|
| ds0.25_it30 (repair A) | 28.0 | 17.8 | 45.9 | 5 |
| ds0.5_it30_sk3c (chosen) | 5.2 | 3.5 | 8.7 | 3 |

5.3 times cheaper at 3 threads. On the quiet machine of the first probe (01:10, 200 scans) repair A took 83 ms per
scan; the ratio, not the absolute value, carries over.

### 6.4 Locked check: loop 2024-12-04

Run once after the choice was frozen (`scripts/runtime_engine/odo_locked.sh ds0.5_it30_sk3c`, 2026-12-25 07:48-08:15):
the chosen odometry on the 4 drives of the loop (2024-12-04-11-56, 12-08, 12-19, 12-34), then the accumulated query
on all 7,627 queries of the route with the frozen engine, map and decision of the main checkout
(`scripts/odo_fix/evaluate.py acc l1204`, the procedure of the A rows of docs/odo_fix.md section 5).

| odometry | direction | queries | found | near | wrong | no answer | bad windows |
|---|---|---:|---:|---:|---:|---:|---:|
| repair A (docs/odo_fix.md) | same | 7,626 | 5,141 | 26 | 0 | 2,459 | 58 |
| repair A | opposite | 1 | 1 | 0 | 0 | 0 | 0 |
| repair A | all | 7,627 | 5,142 | 26 | 0 | 2,459 | 58 (0.8 %) |
| ds0.5_it30_sk3c | same | 7,626 | 5,148 | 0 | 0 | 2,478 | 0 |
| ds0.5_it30_sk3c | opposite | 1 | 1 | 0 | 0 | 0 | 0 |
| ds0.5_it30_sk3c | all | 7,627 | 5,149 | 0 | 0 | 2,478 | 0 |

Bad windows from `evaluate.py windows` (per stored query, as docs/odo_fix.md); median path error 0.029 m against
0.037 m. The check passes: no wrong answer, 7 more found, the 26 near answers are gone, 19 more queries without
an answer (the decision refuses where A answered near or found; 2,478 against 2,459).

## 7. What gave nothing or was not done

- `ds0.5` / `ds0.75` alone (every scan registered): cheaper, but more bad windows on the short road (7.3 %, 13.5 %
  against 5.9 %); rejected by the rule. `nn10`: more bad windows on NCLT.
- Iteration limit: no effect (2.5 iterations on average). Range cut 50 m: worse offsets in the probe.
- The key lookup (`ip_count`, `ip_write`) was read but not changed: its cost is memory reads of the capped sub-cells;
  no change with the same answers was found in the time.
- `lmrule_only` stays off (it drops log10_nfa and count_far from the stored values).
- The float64 fits of the vote (`s2_bins2`) and the regroup were not moved to float32 with a fallback (as
  `regroup_f32` does for the test): too large for tonight.
- The join of the accumulated query: inside the wall time; with `views_one_wait` the window scans need one host wait;
  no separate change.

## 8. Largest remaining costs (final code, k13j100 accumulated query, night hold)

lookup 3.8 ms, fit_vote 2.8 ms (float64 fit of every candidate, about 1/64 of the float32 rate on this GPU), regroup
1.8 ms, lmrule 0.9 ms, vote_decide 0.6 ms, pool 0.6 ms; engine 10.3 of 12.7 ms wall. With a single scan on the own map
(k13) the wall time is 2.8 ms, of which the engine is 1.8 ms. The odometry, at 3 threads, is section 6.3.

## 9. Jetson Orin NX

Not measured: the board was not reachable tonight. What a port needs, from docs/jetson_chain.md: the kernels are
plain CUDA through CuPy RawModule (sm_87 compiles them; no new library). float64 is slow there as well, so E4 (one
float64 fit fewer per candidate) and the options `regroup_f32` / `fit_once` should help most; docs/jetson_chain.md
section 4.5 measured +105 ms per single-scan query on the board with `regroup_f32` off (NCLT, own map, x8 table). E5 removes an O(n^2) loop per
block, which is relatively worse on the board's 8 SMs. The scratch tables of E5 are small (2^tb entries per group,
tb about 12). The odometry choice is the largest gain on the board: small_gicp on the Arm cores at 3 threads, a
third of the registrations and a 0.5 m voxel. To measure: the same `timing.sh` and `odo_time.sh` on the board.

## 10. Files

- Code changes: configs/lidar_benchmarks/unified.toml; src/ellipse_recog/gpu/{cuda/triples.cu, cuda/scale.cu,
  kernels.py, kernels_tri.py, kernels_scale.py, lookup_inplace.py, lmrule_kernels.py, backend_tri.py};
  src/ellipse_recog/methods/ours_gpu.py; src/ellipse_recog/core/lmrules.py. The odometry choice is not yet wired into
  `lc.py` (the accumulated query reads stored rel files; the producer of the rel files must use the chosen variant).
- Scripts: scripts/runtime_engine/ (engine_prof.py, timing.sh, same.py, regress.sh, scan_mirror.py, odo_var.py,
  odo_dev.sh, odo_dev2.sh, odo_kitti09.sh, odo_causal.sh, odo_choice.json, odo_locked.sh, odo_time.sh).
- Outputs: /media/leonard/T9/ellipse-recog/runtime_engine/ (profile/, timing_*.log, odo/, odo_locked/,
  odo_fix_out/); regression rows data/work/cleanup/rte4/ (main checkout).
