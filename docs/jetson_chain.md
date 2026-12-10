# Full chain of the final design on the Jetson (agent "jetson", 2026-12-10/11)

Request (brief "jetson", 2026-12-10): time the final design of our method on an NVIDIA Jetson Orin NX 16 GB, full chain
per query with a stage split, single scan and accumulation, beside BEVPlace++ on the same board, and against map size
and table form. Results (found, wrong) are not reported from the board; the board's answers are only checked for
identity with the workstation. Development data only. Branch `next/jetson` (from `devel` at `3881f61`). Code:
`scripts/jetson/chain_*.py`, `chain_*.sh`. Outputs: `data/work/demos/jetson/chain/` (main checkout): `in/` (exported
inputs), `ws/` (workstation reference runs), `jetson/` (board runs), `logs/`, `tables_jetson.md`, `summary_jetson.json`.

STATUS_PLACEHOLDER

## 1. Set-up

**Design timed** (the final design of docs/runtime_cuda.md section 11): U of the set (NCLT: the scanner values);
front-end (A) = `frontend_cuda` with the object sensor values, the OpenCV corner step on the host, options `fast_nms`
and `overlap` (the stored landmarks, bit for bit); front-end (B) = the corner step on the GPU (`gpu_corners`; timed only,
it does not pass the result check of docs/runtime_cuda.md 10.4); finer index (edge 0.8 m, 32 sub-cells per cell),
quota table of 256 entries per sub-cell, member room 65,536; options `lmrule_only`, `lm_counts`, `regroup_f32`,
`fit_once`, `views_one_wait`; count check (test 2) and rule A (tail model of the best count and of the lead from the
map-only runs of the own map, level 1e-3 on both). Table forms: `x8` (the form recommended for the paper,
docs/scale_lookup.md 14.6), `f32`, `x16`, `none` (no stored descriptors).

**Query sets and maps** (development only; no test sequence was read):
- Block 1 (table 10.5a of docs/runtime_cuda.md): KITTI 13 in the stage-1 form, NCLT 2012-05-26 against the 2012-01-15
  map, MulRan Riverside03 against the Riverside01 map; the 400 queries of `scripts/runtime/chain.py`
  (`query_frames(s, 400)`), the own maps of the chain (`rt_<set>_gpuh` for (A), `rt_<set>_gpu` for (B)). The quota
  tables of these maps did not exist; they were built at the first load into this bench's link folders
  (`chain/maps/link/`), not into the runtime study's folders. Rule A: the map-only statistics of k13 (KITTI) and n0526
  (NCLT) (`scale_lookup/null/<set>_q256.npz`); MulRan Riverside01 has no map-only statistics, so its rows end with the
  count check (rule A costs 0.04-0.05 ms on the other sets).
- Block 2 (tables 14.4 and 14.6 of docs/scale_lookup.md): k13 and n0526, the 400 queries of
  `scripts/runtime/scale_chain.py`; steps own and 100 km (k13), own, 100 km, 300 km and 1,000 km (n0526). The 100 km
  step of n0526 runs on the joint map built from its parts (`ours_u_n0526_j100`, thin engine cache of 75 MB) instead of
  the map with the union cache (6.5 GB): the two quota tables hold the same arrays (all arrays compared, equal), and
  docs/scale_lookup.md 12.2 found the same answers for every query. The 1,000 km step is the stored joint map of the
  test set nclt0204 (`tj1000`; own map NCLT 2012-01-15, the map of n0526), as in 14.3.

**Inputs on the board** (`chain_export.py`; rule J6): per query the levelled float32 scan (the input of every method),
the stored landmarks of the query (U's landmark cache: 400 of 400 queries in every set), and for the accumulation the
earlier views: their odometry poses (the stored scan-to-scan GICP odometry, no ground truth) and the landmarks that the
front-end gave for them on the workstation (as in `chain.py`: the earlier views are not extracted again inside the
clock). Maps: landmark map, engine cache, quota table and chance table of each map; BEVPlace++ map
(`bevplace.npz`: global descriptors, local features, key points, poses of the map entries) and Scan Context map
(`sc.npy` and the poses of the map entries), map-only samples of rule A. No ground-truth pose of a query, no raw data.

**What each time includes** (as on the workstation). Ours: from the levelled float32 scan in host memory to the
decision: upload of the scan, landmark extraction (objects on the GPU, corner step on the host for (A)), with
accumulation the assembly of the earlier views (moved into the query frame by the odometry), query triples, lookup,
fits and vote, groups, result copy, count check (test 2 on the GPU) and rule A. Not included: reading the inputs, the
map load (reported apart). Per query 1 warm-up run and 3 timed runs, the median per query; the tables give the median
and the 90% value over the queries. Front-end = wall time of the extraction; engine = total minus front-end; the
engine stages are CUDA-event intervals (GPU time line with the gaps). BEVPlace++ (released weights, first candidate
checked): top-view image and FAST key points (processor), network (GPU, with the wait), retrieval (all map
descriptors), check of the first candidate (2-point RANSAC, 1,000 hypotheses, GPU). Scan Context: descriptor, ring-key
retrieval, alignment with the 10 candidates (processor). Outside the clock, once per query: one more front-end call for
the landmark check.

**Memory.** Before each row the chain script on the board reads `MemAvailable`; a row runs only if it exceeds the
expected need of the row by 3 GB (rule J4); a watchdog thread in every row ends the row when `MemAvailable` falls below
1.5 GB. Expected need = host memory (peak resident) + GPU memory (torch and CuPy) of the workstation reference run of
the same row + 1.0 GB (CUDA context and libraries); rows without a workstation reference run: the stored GPU peak of the
row + the host arrays of the map (sizes from the array headers) + 1.0 GB. "Map load memory" in the tables = drop of
`MemAvailable` from after the CUDA start to after the map load (host and GPU share the memory on the board).

## 6. Engine on the processor (block 4): not run

The plain C++ engine (`ours_cpu`) runs only the lookup `inplace:fmt=none` without sub-cells (methods/ours_cpu.py).
The final design needs, in the C++ engine, the sub-cell layout (edge 0.8 m, 32 sub-cells), the quota table read with
the cap of 256 per sub-cell and the stored descriptors (x8, f32); that is engine work, so the block was not run (brief).

## 7. BEVPlace++ at map size (block 5): stored sizes, not run

The map-size study of BEVPlace++ (data/work/demos/baseline_scale/report1000.md, set nclt0204, whose own map NCLT
2012-01-15 is the map of n0526) holds its table in part folders (global descriptors, key points and local features per
part) that `scripts/baseline_scale/fullscale.py` (`BevScale`) assembles at the load: float16 global table on the GPU,
float32 rows and local features memory-mapped from disk.

| step | entries | GPU float16 table | global descriptors on disk (float32) | local features on disk | host peak / GPU peak (workstation) | rule J4 / J5 on the board |
|---|---|---|---|---|---|---|
| 100 km | 43,632 | 0.72 GB | 1.44 GB | 3.52 GB | - | fits (not run, see below) |
| 1,000 km | 397,749 | 6.59 GB | 13.17 GB | 32.04 GB | 5.45 / 6.92 GB | does not fit: 45.2 GB on disk against 40 GB for the bench folder (J5); 5.45 + 6.92 + 1.0 + 3 GB margin = 16.4 GB against 15.3 GB of board memory (J4) |

100 km values are the per-entry sizes of the 1,000 km row (16.6 / 33.1 / 80.6 KB per entry) times the entries.
The 100 km step would fit, but its table exists only as the parts plus the assembly code of the study (it reads the
data-set loaders); an export of the assembled table for the board was not built (time; lower priority than blocks 1-3).
