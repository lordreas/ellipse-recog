# Full chain of the final design on the Jetson (agent "jetson", 2026-12-10/11)

Request (brief "jetson", 2026-12-10): time the final design of our method on an NVIDIA Jetson Orin NX 16 GB, full chain
per query with a stage split, single scan and accumulation, beside BEVPlace++ on the same board, and against map size
and table form. Results (found, wrong) are not reported from the board; the board's answers are only checked for
identity with the workstation. Development data only. Branch `next/jetson` (from `devel` at `3881f61`); on `devel` from
`6d10e9d`. Code:
`scripts/jetson/chain_*.py`, `chain_*.sh`. Outputs: `data/work/demos/jetson/chain/` (main checkout): `in/` (exported
inputs), `ws/` (workstation reference runs), `jetson/` (board runs), `logs/`, `tables_jetson.md`, `summary_jetson.json`.

## Status

- **No board run.** The Jetson did not answer during the whole time window: 56 tests (`ssh jetson true`, one per 10
  minutes, 2026-12-10 17:56 to 2026-12-11 03:09), every one "connect to host 10.160.72.189 port 22: No route to host"
  (`logs/wait.log`). No other address arrived. The workstation is on the same subnet (10.160.72.136) and the address
  resolution of the board failed (`ip neigh`: FAILED), so the board was off, off this network or at another address.
  So there is no Jetson time in this document; the tables of section 4 hold the stored workstation values beside
  which the board values go.
- **Prepared and checked on the workstation:** the inputs of 5 query sets (400 queries each), the copy lists (22.4 GiB
  in 5 stages), the bench script that runs unchanged on both machines, the board chain script with the rules J3, J4 and
  J7 built in, 78 board rows in 8 plan files (about 4.6 hours), and 49 workstation reference runs. Every reference run
  gives the stored workstation answers for 400 of 400 queries (section 2), so the board's answers can be checked
  against them row by row.
- The run starts with the commands at the end (section "Commands"); it needs the board for about 5 hours, copies
  included.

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
the same row + 1.0 GB (CUDA context and libraries); n0526 at 300 km f32 and at 1,000 km (no workstation run): the
stored GPU peak of the row + the host memory of the 300 km x8 run with the map arrays of the row's map in place of the
300 km arrays (sizes from the array headers) + 1.0 GB; option rows of block 3: 6.0 GB. "Map load memory" = drop of
`MemAvailable` from after the CUDA start to after the map load (host and GPU share the memory on the board).

## 2. Workstation reference runs (the identity check of the board)

`chain_ws_all.sh`: every row of blocks 1 and 2 whose map needs less than 4 GB of GPU memory (shared GPU lock, 3
threads, `mem_run.sh 10`), one run per query (`--reps 0`; the times of these runs are not reported). Each row against
the stored workstation row of the same queries (`chain_compare.py --ws-check`, `chain/ws_check.json`): all answer fields
(pose, test-2 scores, pick, lead, top pose; block 2 also the top groups, votes, counts and the rule-A decision).

| set | rows | answers equal to the stored row | live landmarks equal to the stored landmark cache |
|---|---|---|---|
| KITTI 13 (block 1) | ours (A) and (B), x8 and f32, single scan and accumulation: 8 | 8 x 400 of 400 (stored: 10.5a round `_final2`) | (A) 400 of 400; (B) 99 of 400 |
| NCLT 2012-05-26 (block 1) | 8 | 8 x 400 of 400 | (A) 400 of 400; (B) 178 of 400 |
| MulRan Riverside03 (block 1) | 8 | 8 x 400 of 400 | (A) 400 of 400; (B) 149 of 400 |
| block 1, BEVPlace++ and Scan Context | 3 + 3 | 6 x 400 of 400 (pose within 1e-6; stored `bev_final2`, `sc_t1`) | - |
| k13 (block 2), own and 100 km | none, x8, x16, f32: 8 | 8 x 400 of 400 (stored: scale_lookup `chain16`) | 400 of 400 |
| n0526 (block 2), own, 100 km (j100), 300 km | 4 + 4 + 3 (300 km f32: 3.9 GB of GPU memory, not run) | 11 x 400 of 400 | 400 of 400 |

Reading: (1) the bench script with its exported inputs reproduces the stored workstation answers; (2) the quota table
(x8 and f32) gives the answers of the finer index with the read cap of the stored 10.5a rows, as docs/scale_lookup.md
12.1 found; (3) (B) changes landmarks (docs/runtime_cuda.md 10.3) but not one of these 400 answers per set. The rows
of the board without a workstation reference run (n0526 300 km f32, 1,000 km) are checked against the stored rows of
`chain16` (the same script semantics, `scale_chain.py`), the option rows of block 3 against the all-options row.

## 3. Prepared board runs

Copy stages (`chain_plan.py copy`, `copy_<stage>.txt`, paths relative to WORK_ROOT; code 12 MB more):

| stage | files | size | content |
|---|---|---|---|
| base | 48 | 6.43 GiB | inputs of the 5 sets; block-1 maps (A) and (B) with their quota tables; BEVPlace++ and Scan Context maps of block 1 (BEVPlace++ 2.9 GB); own maps of k13 and n0526 |
| k13_100 | 4 | 5.08 GiB | k13 at 100 km (its engine cache is the 4.6 GB union cache; the quota table checks its size) |
| n0526_j100 | 4 | 1.10 GiB | n0526 at 100 km (joint map) |
| n0526_jm300 | 4 | 2.59 GiB | n0526 at 300 km |
| n0526_tj1000 | 4 | 7.22 GiB | n0526 at 1,000 km |

Plans (`chain_plan.py plan`, `plan_<stage>.tsv`; one line per row: name, expected need GB, expected time s, arguments;
`plan_all.tsv` = all in this order, 78 rows, about 277 minutes):

| plan | rows | content | minutes (expected) |
|---|---|---|---|
| warm | 9 | 5 queries of each row type: compiles the CUDA kernels of every table form and front-end into the kernel cache, smoke test | 18 |
| b1 | 30 | block 1: per set ours (A) x8 single and accumulation and BEVPlace++ first; then (A) f32, (B) x8 and f32, Scan Context | 101 |
| b2 | 8 | block 2, own maps, forms none, x8, x16, f32 | 21 |
| n0526_j100, k13_100, n0526_jm300, n0526_tj1000 | 4 each | block 2 at 100, 300, 1,000 km, small forms first | 13, 13, 17, 35 |
| b3 | 15 | block 3, NCLT, own map, x8: each option off alone (single scan 6, `views_one_wait` has no effect there; accumulation 7), "blocking sync" wait mode (`--sched 4`) single and accumulation | 60 |

Expected memory need of the block-2 rows on the board (GB, host and GPU; rule J4 runs a row only when `MemAvailable`
exceeds it by 3 GB; the board has 15.3 GB in all, of which the desktop takes part):

| step | none | x8 | x16 | f32 |
|---|---|---|---|---|
| k13 own / n0526 own | 3.2 / 3.0 | 3.5 / 3.2 | 3.4 / 3.2 | 3.3 / 3.0 |
| k13 100 km / n0526 100 km | 4.5 / 4.5 | 4.9 / 4.9 | 5.1 / 5.0 | 5.3 / 5.2 |
| n0526 300 km | 6.9 | 7.6 | 7.8 | 8.2 |
| n0526 1,000 km | 12.0 | 13.1 | 14.2 | 16.4 |

At 1,000 km the need is the stored GPU peak (4.97-9.43 GB, docs/scale_lookup.md 14.4 / 14.6) plus 4.15 GB of map
arrays that the load keeps in host memory (landmark map 3.35 GB, map objects 0.80 GB; sizes from the array headers)
plus the rest of the 300 km process plus 1.0 GB. With the 3 GB margin every form needs 15.0 to 19.4 GB: **expected
"does not fit" in every form**; the chain script records the measured `MemAvailable` beside it. The 300 km rows of
the board measure the real drop of `MemAvailable` (block 2 "map load memory"), from which the 1,000 km need can be
recomputed before the 1,000 km stage. Disk (rule J5): all stages together 22.4 GiB in `work_chain`, plus the earlier
bench folder (7.8 GB on 2026-12-04): below 40 GB if the earlier contents are still there; 15 GB must stay free.

## 4. Stored workstation values (the board values go beside them)

Block 1, docs/runtime_cuda.md table 10.5a (RTX 5090, exclusive lock, ms per query, median / 90% value; finer index
with the read cap of 256, f32, no rule A; the quota table gives the same answers and rule A costs 0.04-0.05 ms):

| set | ours single scan (A) | ours single scan (B) | ours with accumulation (A) | ours with accumulation (B) | BEVPlace++ | Scan Context |
|---|---|---|---|---|---|---|
| KITTI 13 | 6.57 / 7.15 | 5.79 / 6.16 | 10.31 / 11.38 | 9.32 / 9.85 | 16.51 / 16.99 | 5.84 / 6.04 |
| NCLT 2012-05-26 | 7.45 / 8.19 | 6.09 / 6.88 | 13.57 / 14.95 | 12.29 / 13.42 | 13.84 / 14.79 | 4.12 / 4.49 |
| MulRan Riverside03 | 6.65 / 7.39 | 5.77 / 6.61 | 11.75 / 13.29 | 10.82 / 12.62 | 12.94 / 13.29 | 3.82 / 3.94 |

Block 2, docs/scale_lookup.md 14.4 / 14.6 (stored rows `scale_lookup/chain16`; full chain ms, median / 90% value; GPU
GB of the map; map load s):

| set | step | none | x8 | x16 | f32 |
|---|---|---|---|---|---|
| k13 | own | 8.1 / 9.1, 0.02, 0.2 | 7.4 / 8.3, 0.03, 0.2 | 7.3 / 8.2, 0.03, 0.2 | 7.3 / 8.4, 0.04, 0.2 |
| k13 | 100 | 13.4 / 15.0, 0.68, 1.1 | 9.6 / 10.4, 0.86, 4.3 | 9.1 / 9.9, 1.03, 1.2 | 9.3 / 10.6, 1.37, 1.1 |
| n0526 | own | 10.5 / 12.2, 0.08, 0.2 | 8.2 / 9.0, 0.10, 0.3 | 7.8 / 8.7, 0.11, 0.2 | 7.8 / 8.8, 0.15, 0.3 |
| n0526 | 100 | 15.1 / 16.8, 0.91, 3.6 | 10.0 / 10.9, 1.14, 5.7 | 9.6 / 10.5, 1.37, 3.9 | 9.3 / 10.3, 1.83, 4.6 |
| n0526 | 300 | 18.5 / 19.8, 1.97, 11.1 | 10.5 / 11.5, 2.46, 14.4 | 9.9 / 10.7, 2.95, 12.5 | 9.7 / 10.7, 3.92, 9.9 |
| n0526 | 1,000 | 23.3 / 24.7, 4.97, 39.8 | 10.8 / 11.7, 6.07, 52.9 | 10.4 / 11.6, 7.17, 37.4 | 9.9 / 10.8, 9.38, 34.6 |

`chain_compare.py` writes the board tables in this form with both values and their ratio (block 1 against 10.5a,
block 2 against `chain16`), the stage split of ours (10.5b form) and of BEVPlace++, block 3 (difference to all
options), and power (idle and run `VDD_IN`, GPU use before and during, energy per query = mean run power x median
time).

## 5. Engine on the processor (block 4): not run

The plain C++ engine (`ours_cpu`) runs only the lookup `inplace:fmt=none` without sub-cells (methods/ours_cpu.py).
The final design needs, in the C++ engine, the sub-cell layout (edge 0.8 m, 32 sub-cells), the quota table read with
the cap of 256 per sub-cell and the stored descriptors (x8, f32); that is engine work, so the block was not run (brief).

## 6. BEVPlace++ at map size (block 5): stored sizes, not run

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

## 7. Not done

- Every board row (blocks 1, 2, 3 and 6): the board was not reachable (Status).
- Portability on the board is checked only on the workstation: the 59 files that the chain imports parse with the
  Python 3.10 grammar, and no Python 3.11 or numpy 2 name is used outside the `tomli` shim of `scripts/jetson/common.py`.
  The board's packages (torch 2.8.0, CuPy 13.6.0, numpy 1.26.4, CUDA 12.6, Python 3.10.12 on 2026-12-04) were not
  tried with the kernels added since then (quota table, x8 / x16, `lm_counts`, `regroup_f32`, `fit_once`); the plan
  `warm` runs each of them on 5 queries first. No change under `src/` was made. TF32: no override on either machine
  (the torch defaults; each meta file records them).
- Block 4 (section 5) and the BEVPlace++ 100 km row of block 5 (section 6).

## Commands

    # workstation (worktree of next/jetson; data of the main checkout)
    scripts/jetson/chain_ws.sh export chain_export.py                     # inputs -> data/work/demos/jetson/chain/in
    scripts/jetson/chain_ws_all.sh b1 b2                                   # reference rows -> chain/ws
    W="env WORK_ROOT=/home/leonard/git/ellipse-recog/data/work uv run python"
    $W scripts/jetson/chain_compare.py --ws-check                          # reference rows against the stored rows
    $W scripts/jetson/chain_plan.py copy; $W scripts/jetson/chain_plan.py plan
    scripts/jetson/chain_wait.sh "2026-12-11 03:00"                        # one ssh test per 10 minutes
    # board (JETSON_SSH_OPTS="-o HostName=<address>" if the lead gives another address)
    scripts/jetson/chain_board.sh state                                    # power mode, clocks, load, memory, disk
    scripts/jetson/chain_board.sh code; scripts/jetson/chain_board.sh bev  # code; BEVPlace++ upstream if missing
    scripts/jetson/chain_board.sh data base; scripts/jetson/chain_board.sh plans
    ssh -o BatchMode=yes -o ConnectTimeout=10 jetson 'cd ~/ellipse-recog-bench && . venv/bin/activate &&
        WORK_ROOT=$PWD/work_chain python repo_chain/scripts/jetson/chain_bench.py probe --fix'
    export CHAIN_DEADLINE="YYYY-MM-DD HH:MM"                               # end of the board window (rows that would end later are skipped)
    scripts/jetson/chain_board.sh start warm                               # prints the pid of the chain
    scripts/jetson/chain_board.sh wait <pid>; scripts/jetson/chain_board.sh fetch
    scripts/jetson/chain_board.sh start b1; ...; start b2                  # then per large map:
    scripts/jetson/chain_board.sh data n0526_j100; scripts/jetson/chain_board.sh start n0526_j100; ...
    scripts/jetson/chain_board.sh clean n0526_j100                         # likewise k13_100, n0526_jm300, n0526_tj1000
    scripts/jetson/chain_board.sh start b3; scripts/jetson/chain_board.sh fetch
    #   (if the disk holds every stage: data for all stages, then one chain: start all)
    $W scripts/jetson/chain_compare.py                                     # identity, tables -> chain/tables_jetson.md
