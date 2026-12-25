# Code map of the final design (2026-12-23)

Where each stage of the LiDAR place recognition method lives. Final design = docs/map_null.md section 13 (single
scan, method `ours_uf`) and section 15 (accumulated query, method `ours_ufa`). Paths are relative to the repository
root; `src/` = `src/ellipse_recog/`. Parameter values: docs/map_null.md section 13 and the parameter table of the
fact sheet `cb_core.md` (paper folder).

## Names

| Name in the code | Name in the paper outline |
|---|---|
| `ours_uf`, configs `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car` (forests) | the method, single scan |
| `ours_ufa` | accumulated query |
| U, `ours_u_*` | base design without the read cap and sub-cells (ablation; its map folders are those of the final design) |
| `lmrule`, rule `test2`, pick `b` | count check: excess count and re-ranking |
| `lm_score[lm_pick]`, `lm_margin` | excess count s, lead g |
| map null, map-only step, `place_bg` file | decision from the map, map statistics |
| `cell_cap` | read cap per sub-cell |
| `member_cap` | room of the group tables (no effect on answers) |

## Configuration

- `configs/lidar_benchmarks/unified.toml`: `ours_uf_car` (KITTI, MulRan, Boreas Road Trip), `ours_uf_nclt` (NCLT
  scanner values), `ours_ufo_car` (forests, objects only). The three rows have the same engine values.
- `scripts/lidar_benchmarks/lc.py` `unified(method, data)`: picks the row; `OursLC` wraps the method object
  (`make_method('ours_gpu', row)`).

## Front-end (landmarks)

| Stage | File |
|---|---|
| Objects (clusters above ground), GPU | `src/landmarks/frontend_cuda.py` (`FrontendCuda`), kernels `src/gpu/frontend_kernels.py`, `src/gpu/extract_kernels.py` |
| Objects, processor reference (NCLT test runs) | `src/landmarks/objects.py` (`Objects`) |
| Top-view corners (OpenCV Harris on two height bands) | `src/landmarks/topview_corners.py`, GPU raster `src/landmarks/topview_gpu.py` |
| Objects + corners as one set | `frontend_cuda.FrontendCudaExtractor` (car rows); `src/landmarks/objects_topview.py` (NCLT row) |
| Landmark container and cache | `src/landmarks/base.py` (`Landmarks`, `CachedExtractor`) |
| Forest trees | given landmarks (TreeLoc++ exports, DigiForests trunks): `scripts/baseline_scale/forest_mapnull.py` |

## Map build (offline)

| Stage | File |
|---|---|
| Keyframes every 2 m | `scripts/lidar_benchmarks/data.py` `keyframes` |
| Merge of keyframe landmarks, observation records | `src/landmarks/map.py` (`build_landmark_map`, `merge_tagged`) |
| Views (landmarks seen by one keyframe) | `src/methods/ours_engine.py` `boreas_views` |
| Triples per view, descriptor, canonical order | `src/core/tuples.py` `map_tuples`, `src/core/triples.py` `canonical` |
| Stop list (20% in crowded cells) | `src/core/tuples.py` `select_map_tuples` (rule `cap_random`) |
| Engine cache (map triples, descriptors) | `src/methods/ours_engine.py` `build_engine`, `engine_cache_path`; `src/core/engine.py` `Engine.save` |
| Lookup layout (sub-cell order, float32 descriptors) | `src/gpu/layout_cache.py`, `src/gpu/lookup_inplace.py` (`InplaceGrid`) |

## Query (online)

| Stage | File |
|---|---|
| Method object, load, localize | `src/methods/ours_gpu.py` (`OursGpu.load_map`, `_load_map_tri`, `_localize_vote`) |
| Query triples (8 nearest, span 4-40 m, cap 1,024), descriptors, orderings within the slack | `src/gpu/kernels_tri.py`, `src/gpu/backend_tri.py` (`pool`, `descriptors`) |
| Lookup with read cap 256 per sub-cell | `src/gpu/lookup_inplace.py`, kernel `src/gpu/cuda/lookup_inplace.cu` |
| Candidate fit (heading + translation), residual gate, vote bins | `src/gpu/kernels_scale.py`, `src/gpu/cuda/scale.cu` |
| Groups, pooled pairs, pooled 6-DoF fits, regroup, count, output pose | `src/gpu/backend_tri.py` `run_compact`; kernels `src/gpu/cuda/triples.cu`, `src/gpu/cuda/backend.cu`; `src/gpu/vote_ops.py` |
| Accumulated query (earlier scans every 10 m to 60 m, odometry) | `scripts/lidar_benchmarks/lc.py` `Accum`; views per scan: `backend_tri._pool_views` |
| Count check: excess count at 0.3 m against 8 moved poses, pick, lead | `src/core/lmrules.py` (`poses`, `decide`), kernels `src/gpu/lmrule_kernels.py`; called by `ours_gpu._decide_lm` |
| Reference implementation (PyTorch) of the same pipeline | `src/core/engine.py` (`Engine._localize`), `src/core/votes.py`, `src/core/fits.py` |
| Check of the kernels against the reference | `scripts/bench/tri_equality.py`; tests `tests/test_gpu_triples.py`, `tests/test_gpu_scale.py`, `tests/test_lmrules.py` |

## Decision from the map

| Stage | File |
|---|---|
| Map-only step (every map view as a query against its map) | `scripts/lidar_benchmarks/map_null.py` `run_views` (`accstep`, `mapstep`); accumulated views `raw_query` |
| Statistics per view, tail model, level, decision | `src/core/map_statistics.py` (`view_statistics`, `tail_model`, `tail_p`, `level`, `decide`) |
| Decision applied to stored runs (test tables) | `scripts/lidar_benchmarks/map_null.py` `rule_frame`, `cmd_final` |

## Runners and evaluation (paper numbers)

| Set | Runner | Evaluation |
|---|---|---|
| KITTI global localisation | `scripts/kitti_baselines/run_kitti.py --method ours_uf[a]` | `map_null.py final --bench kgl` |
| KITTI, MulRan loop closure | `scripts/lidar_benchmarks/lc.py run --method ours_uf[a]` | `map_null.py final --bench klc|mlc` |
| MulRan across sessions, Sejong, NCLT | `scripts/lidar_benchmarks/xs.py run --method ours_uf[a]` | `map_null.py final --bench mxs|nclt`; `scripts/baseline_scale/sejong_eval.py` |
| Forests (Wild-Places, DigiForests) | `scripts/baseline_scale/forest_mapnull.py run --config ours_ufo_car --out forest_final` | `forest_final_table.py` |
| Boreas Road Trip | `scripts/farm_check/rt.py`, `rt_chain*.sh`; every route: `scripts/boreas/rt_night.py` | `rt_report.py` |
| Joint maps to 1,000 km | `scripts/scale_lookup/` (`bench.py`, `quota*.py`), `scripts/baseline_scale/` (`fullscale.py`, `run1000.sh`) | `scripts/scale_lookup/test_eval.py` |
| Run time (workstation) | `scripts/runtime/chain.py`, `scale_chain.py`, `timing.sh` | docs/runtime_cuda.md |
| Jetson | `scripts/jetson/chain_*.{py,sh}` | `chain_compare.py` |
| Third count form (scan overlap) | `scripts/lidar_benchmarks/overlap.py` | |
| Baselines | `scripts/spires_baselines/run.py` adapters, `scripts/{imlpr,unilgl,segmap,native,forest}/`, `src/methods/{bevplace,scan_context,native_triangle,segmatch}.py` | `lc_eval.py`, `xs_eval.py`, `u_test_eval.py` |

## Script folders added on `devel` from 2026-12-23 (kept after the cleanup)

| Folder | What it is | Document |
|---|---|---|
| `scripts/paper_tables/` | tables of ours against every baseline from the stored rows; GICP check of the MulRan ground truth | docs/paper_tables.md, docs/mulran_truth_check.md |
| `scripts/fp_audit/` | cause of every false answer of the final design, candidate added tests, odometry check of the accumulated query | docs/fp_audit.md |
| `scripts/calibration/` | measured false-answer rate of the decision rule against the set rate eps | docs/calibration.md |
| `scripts/baselines_extra/` | baselines EgoNN + SpectralGV, STD on Sejong, Outram check | docs/baselines_extra.md |
| `scripts/mapclosures/` | baseline MapClosures (wrapper of the authors' code, native and same-data rows, Road Trip) | docs/baseline_mapclosures.md |
| `scripts/outram_protocol/` | final design under the test protocol of Outram (MulRan, 5 m / 10 deg) | docs/outram_protocol.md |
| `scripts/baselines_same/` | baselines on the same joined scans as `ours_ufa`; map-null rule on the baselines' scores | docs/baselines_same_and_mapthreshold.md |
| `scripts/boreas/rt_baselines/` | BEVPlace++, EgoNN, Scan Context, BTC on the Boreas Road Trip queries of our run | docs/boreas_rt_baselines.md |
| `scripts/odo_fix/` | repair of the GICP odometry of the accumulated query on the Road Trip | docs/odo_fix.md |
| `scripts/key_ablation/` | five tuple keys under the final design's vote and count check (own copy of the engine steps) | docs/key_ablation.md |

Road Trip overnight chain (`scripts/boreas/rt_night.py`, `rt_night.sh`; on `devel` since 2026-12-25, branch
`next/boreas-night` rebased): drive roots, odometry of every query drive (`rt_night.py odo`; repair A by default,
files `odo_fix/A/rel_<drive>.npy` on the T9), accumulation row and farm control on every route. Its importers
(`scripts/fp_audit/{odo_check,objcount,rt_diag}.py`, `scripts/mapclosures/rt_acc.py`, `scripts/odo_fix/odo.py`) take
it from `scripts/boreas/` of their checkout, else from the old worktree `.claude/worktrees/boreas-night/`.

## Regression check of a code change

`data/work/cleanup/regress.py` (main checkout, outside git): 300 single-scan and 120 accumulated queries of KITTI 13
and NCLT 2012-05-26, 120 map views of each map (map statistics, both forms) and the Venman pair q04_m03; `compare`
reports every difference against the stored rows of the code of tag before-cleanup-2026-12-23.
