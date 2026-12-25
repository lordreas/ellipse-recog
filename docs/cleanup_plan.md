# Code cleanup of 2026-12-23: keep, remove, not sure

Branch `cleanup/final-only` from `devel` 7756e77f (tag `before-cleanup-2026-12-23`: everything removed here is in the
history). Goal (user): the repository holds one version of the LiDAR method, the frozen final design; the other
demos and all baselines keep working. Method of the inventory: an import graph of `src/`, `scripts/` and `tests/`
(Python imports, `sys.path` imports of sibling scripts, shell scripts that call Python files, the method registry and
the landmark kinds named in configs), the entry points of docs/map_null.md 13 and 15, docs/boreas_rt.md,
docs/scale_lookup.md 13, docs/runtime_cuda.md 11, docs/jetson_chain.md, the baseline documents, and the tests. A file
is removed only when no kept file imports or calls it. Lines = lines of the file at the tag.

## 1. Keep

| Area | Files | Reason |
|---|---|---|
| Engine, CUDA kernels, reference engine | `src/ellipse_recog/core/`, `src/ellipse_recog/gpu/` (with `cuda/`), `src/ellipse_recog/tuplehash/` | final design; reference implementation `core/engine.py`; also used by every other demo |
| Method object | `src/ellipse_recog/methods/ours_gpu.py` and its bases `ours.py`, `ours_vote.py`, `ours_engine.py` | `ours_gpu` inherits from `Ours` and takes `decide`/`VOTE_DEFAULTS` of `ours_vote`; `ours_engine` builds the engine cache and the views |
| Front-ends | `src/ellipse_recog/landmarks/` (objects, top-view corners, `frontend_cuda`, `objects_topview`, map merge) | final design; other kinds serve the other demos |
| Decision from the map | `src/ellipse_recog/core/map_statistics.py` (new), `scripts/lidar_benchmarks/map_null.py` | final design |
| Benchmark runners and evaluation | `scripts/lidar_benchmarks/` (`lc.py`, `xs.py`, `data.py`, `lc_eval.py`, `xs_eval.py`, `u_test_eval.py`, `overlap.py`, `fail_diag.py`, `bits_ours.py`, plots), `scripts/kitti_baselines/`, `scripts/baseline_scale/` (forests, Sejong, 1,000 km), `scripts/farm_check/` (Boreas Road Trip), `scripts/scale_lookup/`, `scripts/mapsize/`, `scripts/selectivity/`, `scripts/synth_saturation/`, `scripts/runtime/`, `scripts/jetson/chain_*`, `scripts/bench/tri_equality.py` | they produced the paper numbers (current-result documents of docs/README.md) |
| Baselines | `scripts/spires_baselines/`, `scripts/imlpr/`, `scripts/unilgl/`, `scripts/segmap/`, `scripts/native/`, `scripts/commerge/`, `scripts/forest/` (TreeLoc++), `scripts/boreas/sg_*` (SegMatch), `scripts/boreas/bevplace_check.py`, `scripts/jetson/bev_*`, `src/ellipse_recog/methods/{bevplace,scan_context,native_triangle,segmatch,group1,visual,dummy}.py` | brief: baselines untouched |
| Other demos | `scripts/aerial/`, `src/ellipse_recog/aerial/`, `scripts/vigor/`, `scripts/floorplan/`, `scripts/vio/`, `scripts/okvis/`, `scripts/lamaria*/`, `scripts/spires/`, `scripts/study/spires_e2e.py` (imported by `scripts/spires/`), `scripts/study/extractor_planes.py` (imported by `scripts/spires/tls_bench.py`), `scripts/cross/cross.py` (used by `scripts/viz/banner.py`), configs of these demos | brief: not previous versions; not refactored |
| Boreas data layer and standard runner | `src/ellipse_recog/boreas/`, `src/ellipse_recog/eval/`, `scripts/boreas/` data tools and run scripts | data access, Boreas RT, baselines on Boreas |

## 2. Removed (by commit topic)

| Topic | Files (lines at the tag) | Reason |
|---|---|---|
| 1. Study scripts of earlier LiDAR versions | `scripts/study/` 65 files (9,122): CPU and upright-free quads, kernels and quad memory, submaps, object features, map oracles, decision without a line, three-plane corners, CSF, vote3d, wrong answer of the lifted cap; `scripts/limits/` 65 (5,413): number formats, freeway opposite direction, two-scan agreement, hash levels on LiDAR; `scripts/bench/` 10 (3,412): vote-first prototype, lookup and query benches of the quads, synthetic scale bench; `scripts/core/` 15 (1,977): engine variants and covariance studies on Boreas validation; `scripts/gpu/`, `scripts/cpu/` (724): config writers of earlier methods; `scripts/selector/` 9 (918, negative); `scripts/wall_landmarks/` 6 (774, negative); `scripts/cross/` 9 of 11 (639, combined variant of 2026-11-20); `scripts/boreas/` 12 (1,517): freeway tables and figures of the earlier frozen methods, ICP gate, stage memory; `scripts/jetson/` 10 (786): engine bench of docs/jetson_runtime.md (superseded by jetson_chain); `scripts/lidar_benchmarks/` U freeze and run scripts, NCLT diagnosis chains (6 files); `scripts/viz/boreas_votes.py`, `scripts/tools/idle_timings.sh` | studies whose purpose was to choose between versions that no longer exist; their documents are marked "superseded", "negative" or belong to docs/README.md 8.3 |
| 2. Earlier method variants | `src/ellipse_recog/cpu/` (2,812 incl. C++ and ISPC) and `methods/ours_cpu.py` (103): the processor engine supported only the combined variant of 2026-11-19 (no sub-cells, no read cap), not the final design; `methods/ours_submap.py` (154); `methods/ours_two_stage.py` (149); `src/ellipse_recog/limits/` (183, two-scan agreement); `landmarks/object_features.py` (190, negative); `landmarks/objects_walls.py` (77, negative); tests of these (`test_cpu_engine`, `test_cpu_vote3d`, `test_two_stage`, `test_odometry`, `test_scanpair`, `test_object_features`; the processor parts of `test_limits`); Boreas configs of these studies (`cpu3d_*`, `vote3d_*`, `twostage`, `scale_features*`, `scale_submap`, `scale_map*`, `corners*`, `csf`), `configs/limits/`, `configs/wall_landmarks/` (18,253 config lines) | earlier versions of the method and their switches |
| 3. Decision from the map | `map_null.py`: commands `accdev` (forms of section 11/14), `sizestep`, `size`, `sizeA`, `slstep`, `slrule` (map-size and size-bench rules), `kglstep` (U's KGL step) and their helpers (394 lines) | studies that chose between forms of the rule; the frozen forms stay (`accstep`, `mapstep`, `final`, `test`, `accdev2`, `frames`, `diag`, `report`, `levels`) |

Moved, not removed: the rule (tail model, level, statistics per view, window of the accumulated views) from
`map_null.py` to `src/ellipse_recog/core/map_statistics.py`, unchanged, with the names of the paper outline;
`map_null.py` imports it under the old names; `lc.Accum` takes its window constants from there.

Documents stay. Each document that names removed code has the line "code removed on 2026-12-23, see tag
before-cleanup-2026-12-23" below its title (32 documents).

## 3. Not sure (kept, for the user)

| Item | Lines | Why kept |
|---|---|---|
| U (`ours_u_*`, `ours_uo_car`, `ours_ua`) in `unified.toml` and the runners | - | U's rows are the map builder of the final design (map folders `ours_u`), the "no read cap" ablation of docs/scale_lookup.md 11, and `ours_ua` defines the scans of the same-data baseline rows; about 30 kept scripts name them |
| Stage-1 `ours` (`configs/boreas/kernels_gs.toml` `ours_gpu_tri_comb`), `lc.OursLC` default, `run_kitti.Ours` | - | used by kept figure and study scripts (`plots_matrix.py`, `viz/ablations_matrix.py`, `mapsize.py`, `nclt_diag.py`) and by Spires |
| Options of `ours_gpu` and the back-ends that are off in the final design (quads, `top_count`, lookup forms f16 / fx16 / rel8 / proj, kd-tree and hash-grid lookups, live extraction, NFA line, covariance gate, levels, attribute keys) | about 5,000 in `methods/ours_gpu.py`, `gpu/backend.py`, `gpu/lookup_*.py`, `gpu/vote3d.py`, `core/decision.py`, `core/levels.py` | each is used by a kept demo (Spires e2e quads, satellite levels and attribute keys, VIGOR, EuRoC covariance) or by a kept result (x8 and quota tables of the 1,000 km maps, 16-bit forms of docs/scale_lookup.md); removing them means removing those results |
| Boreas-phase configs of the standard runner (`configs/boreas/{main,engine,vote,gpu,improve,noline,both,freeway,freeway_gpu,mono,extract_gpu,bevplace,baseline_tuning}.toml`) | 6,110 | baselines and run scripts of the closed Boreas evaluation name them; `freeway_gpu.toml` is read by `scripts/jetson/common.py` |
| `src/ellipse_recog/submap/` | 650 | used by the SegMatch baseline (`scripts/boreas/sg_lib.py`, `sg_train.py`) |
| Camera landmark study (`scripts/study/{camera_landmarks,camlm,fewframe_depth,posesearch,redetect,selection,submap}.py`), `scripts/study/proj4/`, `methods/ours_mono.py` | 4,958 | camera direction, not a LiDAR version |
| Synthetic early phase (`src/ellipse_recog/synthetic/`, `scripts/synthetic/`, console script of `pyproject.toml`) | about 6,700 | not a LiDAR version; the project's console entry point |
| `scripts/lidar_benchmarks/{nclt_diag.py,place_bg.py,u_eval.py,nclt_lmeval.py,plots_u.py,common_thr.py}` | 2,000 | loaders and the map-only file format used by `map_null.py`, `bits_ours.py` and the baseline rows with one threshold |
| `src/ellipse_recog/eval/merge.py`, `viz/plots.py`, `__main__.py` | 169 | command-line tools of the standard runner, no importer |

## 4. Checks

- Tests: `env -u PYTHONPATH uv run pytest -q` after each topic (all pass).
- Regression of the final design (`data/work/cleanup/regress.py`, main checkout): reference rows from the code of
  the tag, then the same rows after each topic; result in docs/code_map.md and the final report of the cleanup.

## 5. Rebase onto `devel` 4b6e7c1a (2026-12-24)

- Rebase of the four cleanup commits onto `devel` 4b6e7c1a (15 commits after the tag): no conflicts. `devel` added
  files only; it changed no file that the cleanup removes or edits. The lines of both sides in `docs/README.md` and
  `docs/boreas_log.md` are kept. Line counts of sections 2 and 3 are unchanged.
- Import check of the script folders added on `devel` (`scripts/paper_tables/`, `fp_audit/`, `calibration/`,
  `baselines_extra/`, `mapclosures/`, `outram_protocol/`, `baselines_same/`, `boreas/rt_baselines/`, `odo_fix/`):
  1. static (ast), against a checkout of `devel`: every import of `ellipse_recog` and of `scripts/` files on the
     `sys.path`, every name taken with `from X import` and every attribute `alias.name` of such a module, every repo
     path in a string, every script and path that the shell scripts call;
  2. actual import of each Python file (top level, no main) in its own process, package from the branch; 39 of 41
     files (`fp_audit/odo_figure.py` and `odo_table.py` compute at the top level and have the static check only).
  Result: nothing that these scripts use was removed; no file restored. The same holds for the subcommands of
  `map_null.py` that the cleanup removed (no new script calls them).
- Outside `devel`: `fp_audit/{odo_check,objcount,rt_diag}.py`, `mapclosures/rt_acc.py` and `odo_fix/` (through
  `odo.py`) import `rt_night.py` from the worktree `.claude/worktrees/boreas-night/` (branch `next/boreas-night`).
  They import only in the main checkout, before and after the cleanup.
- Jetson scripts (dead option removed, the smaller change; the engine and the configs it named are gone):
  `scripts/jetson/bev_bench.py` loses `--engine cpu` and `--threads`; `scripts/jetson/common.py` loses the rows
  `*_cpu` (processor engine) and `gs_quad8` / `fw_quad8` (configs `configs/boreas/cpu3d_*.toml`, removed) and the
  processor branch of `method_params`; the example in `bev_jetson.sh` names `--stages`. The GPU rows are unchanged.
- Engine fix on top (docs/boreas_log.md, 2026-12-24): `gpu/vote_ops.py` `match_objects` packs the grid entry in 40
  bits instead of 20; test `tests/test_match_objects_large.py`.
- Checks after the rebase and the two changes above: tests pass (513 passed, 8 skipped); regression of section 4
  (tag `t5` against the rows of the code of the tag): 1,382 rows (KITTI 422, NCLT 422, Venman 538), 0
  differences, largest numeric difference 0.

## 6. Branch `next/boreas-night` on `devel` (2026-12-25)

- Rebase of its 3 commits (`scripts/boreas/rt_night.py`, `rt_night.sh`; head 178d57fc, worktree left as it is) onto
  `devel` 8d87568e: no conflicts (the branch adds two files only). Branch `integrate/boreas-night`, then `devel`
  fast-forwarded.
- What the Road Trip runs (single scan, accumulated query, farm control) need of the files the cleanup removed:
  nothing. Static check (ast) of `rt_night.py`, `farm_check/rt.py` and `farm_check/farm_run.py` against `devel`:
  every `alias.name` of `lc`, `map_null`, `farm_run`, `rt` and every name taken with `from X import` exists; every
  script path the files name exists; `rt_night.py` and its importers load from the new place. No file restored.
- Tests: `pytest -q` passes in the worktree (interpreter of the main checkout, `PYTHONPATH` of the worktree).

