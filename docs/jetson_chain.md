# Full chain of the final design on the Jetson (agent "jetson", 2026-12-10/12)

Request (brief "jetson", 2026-12-10): time the final design of our method on an NVIDIA Jetson Orin NX 16 GB, full chain
per query with a stage split, single scan and accumulation, beside BEVPlace++ on the same board, and against map size
and table form. Results (found, wrong) are not reported from the board; the board's answers are only checked for
identity with the workstation. Development data only. Preparation on branch `next/jetson` (from `devel` at
`3881f61`; on `devel` from `6d10e9d`), board run on `next/jetson-run` (from `devel` at `cbd838d`). Code:
`scripts/jetson/chain_*.py`, `chain_*.sh`. Outputs: `data/work/demos/jetson/chain/` (main checkout): `in/` (exported
inputs), `ws/` and `acc8/` (workstation reference rows), `jetson/` (board rows, `marks.txt`, tegrastats logs), `logs/`,
`tables_jetson.md`, `summary_jetson.json`.

## Status (2026-12-12 06:20)

- **Board run done.** The board answered on 2026-12-11 19:45 at 10.160.72.237 (Wi-Fi `eth-iot`; its host key is that
  of the old address 10.160.72.189). The first window failed: 56 tests from 2026-12-10 17:56 to 2026-12-11 03:09, every
  one "No route to host" at 10.160.72.189 (`logs/wait.log`). Board rows 2026-12-11 19:57 to 2026-12-12 06:14: 9
  warm-up rows and 72 timed rows (block 1: 30; block 2: 20; block 3: 15; accumulation with x8 and f32: 7), all with exit
  code 0; no other user's job, no row under load, no watchdog stop.
- **Not run:** the 6 rows at 1,000 km (rule J4: measured-based need 10.1-15.2 GB against 11.3 GB available minus the
  3 GB margin; section 4.3), block 4 (no engine switch, section 5), block 5 (section 6).
- **Result.** On the board the full chain of ours takes 115-188 ms per query with a single scan and 223-569 ms with
  accumulation (own maps of the three development sets, median), BEVPlace++ 98-108 ms and Scan Context 17-24 ms. **Ours
  is slower than BEVPlace++ on the board in every row**; on the workstation ours (single scan) is 2-2.5 times faster.
  The board takes 18-30 times the workstation time for ours with a single scan, 22-38 times with accumulation, 6.5-7.5
  times for BEVPlace++ and 4.1-4.4 times for Scan Context (section 4.1). The largest stages of ours are the lookup (x8: 37-62 ms
  single scan, 170-271 ms with accumulation) and the groups (32-45 ms single scan). The front-end takes 23-32 ms.
- **Table forms on the board:** f32 is the fastest form (x8 costs 13-37 ms more with a single scan and 76-155 ms more
  with accumulation; x16 lies between; "none" is 1.2-3.7 times f32). Map size: from the own map to 300 km the NCLT
  chain grows from 151 to 233 ms (f32) and from 189 to 306 ms (x8).
- **Identity:** where the live landmarks equal the workstation's, every board answer equals the workstation answer
  (poses within 1e-6 m; in every row all queries with equal landmarks). The OpenCV corner step of front-end (A) on the
  board's Arm cores moves 1-3 corners per scan by one pixel (0.11-0.21 m; objects equal), so the landmarks are equal in
  76-210 of 400 scans per set. Rule A then decides the same in 393-400 of 400 queries per row, and the answers accepted
  on both machines differ by at most 0.03 m (KITTI, Sejong), 0.22 m (MulRan) and 1.46 m / 5.0 deg (NCLT).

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

**Board and conditions (measured, nothing changed).** NVIDIA Jetson Orin NX 16 GB, Jetson Linux R36.4.7 (JetPack 6),
kernel 5.15.148-tegra, 15.3 GB memory, 458-466 GB disk free. Power mode MAXN (`nvpmodel -q`); processor governor
`schedutil` (cores at 0.73-1.98 GHz in 20 samples during a row); GPU clock governor `nvhost_podgov` (306-918 MHz;
918 MHz in 20 of 20 samples during a row). Software: the bench venv of 2026-12-04 unchanged (Python 3.10.12, numpy
1.26.4, torch 2.8.0 with CUDA 12.6, CuPy 13.6.0, OpenCV 4.10.0, scipy 1.15.3); no package installed; TF32 the torch
defaults on both machines (cuDNN allowed, matmul off). One login session of the board's user (desktop, gnome-shell
0.2% of one core), no other compute job: before every row the GPU use (GR3D, 10 s) was 0% and the load average 0.1-1.7
(8 cores); MemAvailable before the rows 11.0-12.4 GB. 8 processor threads (`OMP_NUM_THREADS=8`). The board's
`MemAvailable` fell from 13.0 GB (19:46) to 11.3 GB (06:12) while only 1.2 GB were in processes after the runs (the
rest is held below the process level; not examined). Power: `VDD_IN` of `tegrastats` every 500 ms (no sudo).

**Deviations from the plan of 2026-12-10.**
1. The chain script read the plan path after its change of folder; the first warm-up start ran no row (fixed in
   `chain_jetson.sh`, started again).
2. Rule A of the accumulation rows: the statistics of accumulated map views (`map_null/bg_final_accrw`; NCLT, MulRan
   Riverside01, Sejong01), added on 2026-12-11 (docs/runtime_cuda.md section 12); the stage-1 map of KITTI 13 has none,
   so its accumulation rows end with the count check. MulRan single scan: rule A with the single-view statistics of
   Riverside01 (added the same day). The references of the board's accumulation rows are therefore the workstation rows
   of 2026-12-11 with the same code (`acc8/`, exclusive lock).
3. The NCLT accumulation rows at 100 km run on the joint map `j100` (thin engine cache) instead of the union map: the
   workstation rows on `j100` equal the union-map rows in 400 of 400 queries (x8 and f32).
4. The 1,000 km rows: the need was recomputed from the board's own 300 km rows (section 4.3) instead of the
   workstation estimate; no row could pass rule J4, so the 7.2 GB of 1,000 km map files were not copied.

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
Added on 2026-12-11: the accumulation rows with x8 and f32 of docs/runtime_cuda.md section 12 (`acc8/`, the code of
the board) for the board's accumulation rows and for its single-scan (A) x8 rows, and the NCLT accumulation rows on the
joint 100 km map (`ws/`). The identity check counts a query as equal when every answer field is equal (pose and top pose
within 1e-6 m, test-2 scores, pick, lead and top groups exactly); it also counts the queries whose live landmarks are
equal on both machines and the answers among them, and compares the decision of rule A.

## 3. Board runs

Copy (`chain_board.sh data`, rsync over the Wi-Fi): stages base (7.78 GiB; now with the inputs of the Sejong and NCLT
accumulation sets and the Sejong01 map), n0526_j100 (1.10), k13_100 (5.08) and n0526_jm300 (2.59): 17 GB in 10
minutes. Not copied: n0526_tj1000 (7.22 GiB; no 1,000 km row could pass rule J4). Probe (`chain_bench.py probe
--fix`): every copied map present, every quota table valid for its copied engine cache. Stages: warm 19:57-20:01 (9 rows
of 5 queries), b1 20:02-23:13 (30 rows), main 23:14-06:12 (block 2 own / 100 km / 300 km, block 3, accumulation with x8
and f32: 42 rows), 1,000 km 06:13-06:14 (6 rows skipped). Before every row: 10 s of `tegrastats` (GPU use, board power)
and the load average (rule J3), `MemAvailable` against the need (rule J4), the deadline (`CHAIN_DEADLINE` 2026-12-13
20:00). Clean-up (rule J5): the 100 km and 300 km copies were deleted on 2026-12-12 at 06:20; the bench folder holds
18 GB (`work_chain` 8.0 GB: code, results, inputs, own maps, BEVPlace++ and Scan Context maps of block 1).

## 4. Results on the board

### 4.1 Block 1: full chain per query (table 10.5a on the board)

ms per query, median / 90% value over 400 queries (1 warm-up and 3 timed runs per query, the median per query). The
workstation values: table 10.5a (stored 2026-12-08: f32 with the read cap of 256, no rule A) and, for the same form and
code, the rows of docs/runtime_cuda.md section 12 (2026-12-11, exclusive lock). Ratio = board / workstation of the same
form where it exists, else / 10.5a. Equal answers and equal live landmarks: of 400, against the workstation reference
rows (section 2).

| set | row | board | workstation 10.5a | workstation, same form | ratio | equal answers | landmarks equal |
|---|---|---|---|---|---|---|---|
| KITTI 13 | ours single scan (A) x8 | 130.6 / 146.7 | 6.6 / 7.2 | 6.8 / 7.4 | 19.2 | 136 | 85 |
| KITTI 13 | ours single scan (A) f32 | 117.1 / 127.4 | 6.6 / 7.2 | - | 17.8 | 136 | 85 |
| KITTI 13 | ours single scan (B) x8 | 127.4 / 143.3 | 5.8 / 6.2 | - | 22.0 | 207 | 137 |
| KITTI 13 | ours single scan (B) f32 | 114.7 / 126.1 | 5.8 / 6.2 | - | 19.8 | 207 | 137 |
| KITTI 13 | ours accumulation (A) x8 | 300.7 / 359.0 | 10.3 / 11.4 | 11.3 / 12.3 | 26.6 | 137 | 85 |
| KITTI 13 | ours accumulation (A) f32 | 224.1 / 262.4 | 10.3 / 11.4 | 10.0 / 10.9 | 22.4 | 137 | 85 |
| KITTI 13 | ours accumulation (B) x8 | 299.4 / 357.2 | 9.3 / 9.9 | 10.2 / 11.0 | 29.4 | 214 | 137 |
| KITTI 13 | ours accumulation (B) f32 | 223.2 / 260.1 | 9.3 / 9.9 | 9.0 / 9.6 | 24.8 | 214 | 137 |
| KITTI 13 | BEVPlace++ | 107.9 / 112.1 | 16.5 / 17.0 | 16.7 / 17.4 | 6.5 | 365 | - |
| KITTI 13 | Scan Context | 23.7 / 24.4 | 5.8 / 6.0 | - | 4.1 | 400 | - |
| NCLT 2012-05-26 | ours single scan (A) x8 | 187.5 / 225.4 | 7.5 / 8.2 | 8.1 / 9.0 | 23.1 | 178 | 155 |
| NCLT 2012-05-26 | ours single scan (A) f32 | 150.9 / 178.2 | 7.5 / 8.2 | - | 20.2 | 178 | 155 |
| NCLT 2012-05-26 | ours single scan (B) x8 | 179.6 / 220.0 | 6.1 / 6.9 | - | 29.5 | 206 | 189 |
| NCLT 2012-05-26 | ours single scan (B) f32 | 142.1 / 171.8 | 6.1 / 6.9 | - | 23.3 | 206 | 189 |
| NCLT 2012-05-26 | ours accumulation (A) x8 | 569.1 / 624.2 | 13.6 / 14.9 | 15.9 / 17.8 | 35.8 | 185 | 155 |
| NCLT 2012-05-26 | ours accumulation (A) f32 | 415.1 / 455.0 | 13.6 / 14.9 | 13.7 / 15.1 | 30.3 | 185 | 155 |
| NCLT 2012-05-26 | ours accumulation (B) x8 | 562.2 / 617.6 | 12.3 / 13.4 | 14.7 / 16.1 | 38.2 | 208 | 189 |
| NCLT 2012-05-26 | ours accumulation (B) f32 | 406.2 / 446.1 | 12.3 / 13.4 | 12.4 / 13.5 | 32.8 | 208 | 189 |
| NCLT 2012-05-26 | BEVPlace++ | 102.0 / 105.1 | 13.8 / 14.8 | 13.6 / 14.3 | 7.5 | 373 | - |
| NCLT 2012-05-26 | Scan Context | 18.0 / 19.5 | 4.1 / 4.5 | - | 4.4 | 400 | - |
| MulRan Riverside03 | ours single scan (A) x8 | 154.9 / 199.0 | 6.6 / 7.4 | 7.2 / 8.0 | 21.5 | 171 | 146 |
| MulRan Riverside03 | ours single scan (A) f32 | 126.9 / 155.5 | 6.6 / 7.4 | - | 19.1 | 171 | 146 |
| MulRan Riverside03 | ours single scan (B) x8 | 153.8 / 197.6 | 5.8 / 6.6 | - | 26.7 | 206 | 169 |
| MulRan Riverside03 | ours single scan (B) f32 | 123.3 / 155.2 | 5.8 / 6.6 | - | 21.4 | 206 | 169 |
| MulRan Riverside03 | ours accumulation (A) x8 | 434.6 / 560.1 | 11.8 / 13.3 | 14.6 / 17.0 | 29.8 | 180 | 146 |
| MulRan Riverside03 | ours accumulation (A) f32 | 313.7 / 403.9 | 11.8 / 13.3 | 11.9 / 13.6 | 26.4 | 180 | 146 |
| MulRan Riverside03 | ours accumulation (B) x8 | 430.7 / 561.4 | 10.8 / 12.6 | 12.7 / 15.0 | 33.9 | 211 | 169 |
| MulRan Riverside03 | ours accumulation (B) f32 | 311.0 / 404.6 | 10.8 / 12.6 | 11.0 / 12.8 | 28.3 | 211 | 169 |
| MulRan Riverside03 | BEVPlace++ | 98.5 / 101.0 | 12.9 / 13.3 | 13.2 / 13.7 | 7.5 | 374 | - |
| MulRan Riverside03 | Scan Context | 16.9 / 17.4 | 3.8 / 3.9 | - | 4.4 | 400 | - |

- On the board ours is slower than BEVPlace++ in every row: single scan 115-188 ms against 98-108 ms, accumulation
  223-569 ms. On the workstation the single scan of ours is 2-2.5 times faster than BEVPlace++.
- The board takes 18-30 times the workstation time for ours with a single scan and 22-38 times with accumulation, but
  only 6.5-7.5 times for BEVPlace++ (its network is one dense convolution pass) and 4.1-4.4 times for Scan Context
  (processor).
- f32 is faster than x8 on the board: 13.5 (KITTI), 36.6 (NCLT) and 28.0 ms (MulRan) with a single scan, 76.6, 154.0
  and 120.9 ms with accumulation. On the workstation x8 costs 0.1-0.3 ms with a single scan.
- (B) (corner step on the GPU) saves 1-9 ms against (A) on the board (front-end 22.7-30.9 ms against 29.0-32.4 ms).

### 4.2 Stages of ours on the board (median ms; each stage its own median)

| row | front-end | assembly | triples | lookup | fits and vote | groups | result copy | host | count check | rule A | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI, single (A) x8 | 31.70 | - | 2.69 | **39.08** | 10.47 | 31.83 | 0.63 | 1.42 | 9.81 | 0.24 | 130.62 |
| KITTI, single (A) f32 | 32.03 | - | 2.70 | 21.67 | 11.13 | **34.33** | 0.47 | 1.44 | 10.29 | 0.24 | 117.09 |
| KITTI, accumulation (A) x8 | 31.61 | 1.57 | 5.83 | **170.39** | 21.86 | 47.07 | 0.90 | 1.65 | 18.24 | - | 300.74 |
| KITTI, accumulation (A) f32 | 31.89 | 1.58 | 5.96 | **93.55** | 20.80 | 47.00 | 0.88 | 1.65 | 18.19 | - | 224.15 |
| NCLT, single (A) x8 | 32.16 | - | 2.65 | **61.90** | 31.91 | 45.19 | 0.59 | 1.38 | 9.41 | 0.33 | 187.51 |
| NCLT, single (A) f32 | 32.19 | - | 2.62 | 25.04 | 31.68 | **45.23** | 0.63 | 1.37 | 9.47 | 0.33 | 150.88 |
| NCLT, accumulation (A) x8 | 32.37 | 1.76 | 5.99 | **270.38** | 125.27 | 112.08 | 0.72 | 1.55 | 17.29 | 0.34 | 569.12 |
| NCLT, accumulation (A) f32 | 32.27 | 1.82 | 5.84 | 119.40 | **125.13** | 112.11 | 0.70 | 1.54 | 17.33 | 0.34 | 415.13 |
| MulRan, single (A) x8 | 29.23 | - | 2.65 | **51.90** | 20.79 | 37.76 | 0.60 | 1.39 | 9.67 | 0.24 | 154.91 |
| MulRan, single (A) f32 | 28.99 | - | 2.70 | 22.69 | 21.11 | **38.38** | 0.58 | 1.40 | 9.73 | 0.24 | 126.87 |
| MulRan, accumulation (A) x8 | 29.23 | 1.59 | 5.77 | **225.43** | 70.75 | 78.91 | 0.91 | 1.63 | 20.62 | 0.25 | 434.59 |
| MulRan, accumulation (A) f32 | 29.09 | 1.54 | 5.82 | **106.04** | 70.81 | 78.63 | 0.86 | 1.62 | 20.50 | 0.24 | 313.73 |

Largest stage (bold): the lookup in every x8 row and in the f32 accumulation rows of KITTI and MulRan; the groups
(members, pooled fit, regroup, group fit) in the f32 single-scan rows; the fits and vote in the NCLT f32 accumulation
row. (B) rows: the same engine stages within 1 ms, front-end 22.7-30.9 ms.

BEVPlace++ on the board (median ms; image and key points on the processor, network on the GPU, retrieval, check of the
first candidate): KITTI 18.65 / 79.56 / 1.00 / 8.48 (total 107.89); NCLT 9.73 / 79.97 / 3.69 / 8.43 (102.00); MulRan
8.31 / 79.11 / 2.55 / 8.49 (98.54). The network takes 79-80 ms, 8 times its 10 ms on the workstation.

### 4.3 Block 2: map size and table form (tables 14.4 / 14.6 on the board)

ms per query, median / 90% value, 400 queries. Workstation = the stored rows of 14.4 / 14.6 (chain16). Need = the drop
of `MemAvailable` from the start of the process to its lowest value during the row (host and GPU). n0526 at 100 km
runs on the joint map `j100` (the same quota table as the stored 100 km map).

| set | step | form | front-end | engine | total | workstation | ratio | map GPU GB | need GB | map load s | equal answers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k13 | own | none | 32.0 / 37.9 | 110.2 / 144.3 | 142.4 / 173.3 | 8.1 / 9.1 | 17.5 | 0.02 | 0.64 | 2.4 | 130 |
| k13 | own | x8 | 32.1 / 38.1 | 97.8 / 115.6 | 130.0 / 145.6 | 7.4 / 8.3 | 17.5 | 0.03 | 0.73 | 4.1 | 130 |
| k13 | own | x16 | 32.1 / 38.6 | 86.3 / 96.7 | 119.1 / 129.8 | 7.3 / 8.2 | 16.4 | 0.03 | 0.73 | 3.9 | 130 |
| k13 | own | f32 | 32.3 / 38.6 | 84.8 / 95.0 | 117.7 / 127.9 | 7.3 / 8.4 | 16.1 | 0.04 | 0.64 | 2.1 | 130 |
| k13 | 100 | none | 31.3 / 37.4 | 337.5 / 397.9 | 368.0 / 426.9 | 13.4 / 14.9 | 27.5 | 0.68 | 0.65 | 5.8 | 110 |
| k13 | 100 | x8 | 31.9 / 37.5 | 209.2 / 236.0 | 240.5 / 266.3 | 9.6 / 10.4 | 25.1 | 0.86 | 2.04 | 8.6 | 110 |
| k13 | 100 | x16 | 32.0 / 37.8 | 166.5 / 188.0 | 198.0 / 219.3 | 9.1 / 9.9 | 21.8 | 1.03 | 2.60 | 8.7 | 110 |
| k13 | 100 | f32 | 31.7 / 37.8 | 152.1 / 171.4 | 183.6 / 202.1 | 9.3 / 10.6 | 19.7 | 1.37 | 1.15 | 5.3 | 110 |
| n0526 | own | none | 32.2 / 35.3 | 228.1 / 304.8 | 260.6 / 333.7 | 10.5 / 12.2 | 24.9 | 0.08 | 0.65 | 2.7 | 179 |
| n0526 | own | x8 | 32.2 / 35.4 | 157.1 / 197.0 | 188.6 / 226.0 | 8.1 / 9.0 | 23.1 | 0.10 | 0.78 | 4.4 | 179 |
| n0526 | own | x16 | 32.1 / 35.3 | 127.2 / 160.8 | 158.9 / 189.2 | 7.8 / 8.7 | 20.5 | 0.11 | 0.74 | 4.2 | 179 |
| n0526 | own | f32 | 32.2 / 35.4 | 119.6 / 150.4 | 151.2 / 179.1 | 7.8 / 8.8 | 19.4 | 0.15 | 0.68 | 2.2 | 179 |
| n0526 | 100 (j100) | none | 31.4 / 34.7 | 443.5 / 519.3 | 474.0 / 548.1 | 15.0 / 16.8 | 31.5 | 0.91 | 1.76 | 7.5 | 177 |
| n0526 | 100 (j100) | x8 | 32.2 / 35.4 | 252.5 / 292.0 | 283.5 / 320.5 | 10.0 / 10.9 | 28.3 | 1.14 | 2.36 | 10.3 | 177 |
| n0526 | 100 (j100) | x16 | 32.0 / 35.3 | 202.8 / 235.8 | 233.7 / 263.8 | 9.6 / 10.5 | 24.3 | 1.37 | 2.82 | 9.7 | 177 |
| n0526 | 100 (j100) | f32 | 32.1 / 35.3 | 184.8 / 215.7 | 215.6 / 244.9 | 9.3 / 10.3 | 23.1 | 1.83 | 1.81 | 6.4 | 177 |
| n0526 | 300 | none | 32.2 / 35.4 | 817.6 / 931.4 | 849.6 / 961.2 | 18.5 / 19.8 | 45.8 | 1.97 | 3.23 | 17.7 | 180 |
| n0526 | 300 | x8 | 32.3 / 35.5 | 275.1 / 310.5 | 306.4 / 340.2 | 10.5 / 11.5 | 29.1 | 2.46 | 4.54 | 20.3 | 180 |
| n0526 | 300 | x16 | 32.2 / 35.4 | 220.5 / 250.8 | 251.3 / 280.1 | 9.9 / 10.7 | 25.5 | 2.95 | 5.44 | 20.9 | 180 |
| n0526 | 300 | f32 | 32.2 / 35.6 | 201.4 / 229.5 | 232.6 / 260.2 | 9.7 / 10.7 | 23.9 | 3.92 | 5.14 | 14.5 | 180 (stored row) |
| n0526 | 1,000 | none / x8 / x16 / f32 | skipped by rule J4: need about 10.1 / 12.0 / 13.6 / 14.5 GB, MemAvailable 11.30 GB (needs at most 8.30 GB with the 3 GB margin) | | | 23.3 / 10.8 / 10.4 / 9.9 | | 4.97 / 6.07 / 7.17 / 9.38 (workstation) | | | |

- Every form grows with the map on the board, the form without stored descriptors most (n0526: 261 ms own, 474 ms at
  100 km, 850 ms at 300 km). f32 is the fastest form at every step (n0526: 151 / 216 / 233 ms); on n0526 x8 costs
  37-74 ms more and x16 8-19 ms more. On the workstation the forms x8, x16 and f32 lie within 1 ms of each other.
- Need on the board: up to 5.4 GB at 300 km. The 1,000 km need was computed from the measured 300 km need of each form
  plus the measured differences to 1,000 km: host map arrays +2.99 GB (landmark map and map objects, array headers),
  GPU map +3.0 / +3.6 / +4.2 / +5.5 GB (stored GPU peaks of 14.4 / 14.6), CuPy arrays +0.9 GB (workstation rows of
  section 12 of runtime_cuda.md). With accumulation: x8 12.7 GB, f32 15.2 GB. MemAvailable at the start of the stage:
  11.30 GB.

### 4.4 Accumulation with x8 and f32 (docs/runtime_cuda.md section 12 on the board)

| row | board | workstation (2026-12-11) | ratio | equal answers | rule A same; answers accepted on both: largest pose difference | need GB | map load s |
|---|---|---|---|---|---|---|---|
| Sejong, accumulation x8 | 511.4 / 621.6 | 15.0 / 17.1 | 34.1 | 242 | 399; 0.008 m / 0.03 deg | 1.43 | 5.5 |
| Sejong, accumulation f32 | 367.3 / 441.6 | 12.8 / 14.5 | 28.7 | 242 | 399; 0.008 m / 0.03 deg | 1.20 | 2.9 |
| Sejong, single scan x8 | 161.6 / 210.5 | 7.4 / 8.3 | 21.8 | 232 | 398; 0.024 m / 0.11 deg | 1.43 | 5.4 |
| NCLT 0526 own, accumulation x8 | 573.7 / 623.4 | 16.1 / 17.6 | 35.6 | 182 | 399; 1.46 m / 4.97 deg | 0.85 | 4.5 |
| NCLT 0526 own, accumulation f32 | 418.9 / 454.5 | 13.9 / 15.5 | 30.1 | 182 | 399; 1.46 m / 4.97 deg | 0.78 | 2.3 |
| NCLT 0526 100 km (j100), accumulation x8 | 662.2 / 674.6 | 18.0 / 18.9 | 36.8 | 181 | 395; 0.43 m / 3.08 deg | 3.06 | 10.3 |
| NCLT 0526 100 km (j100), accumulation f32 | 438.4 / 449.7 | 15.9 / 16.8 | 27.6 | 181 | 395; 0.43 m / 3.08 deg | 2.83 | 6.4 |
| NCLT 0526 1,000 km, accumulation x8 / f32 | skipped by rule J4 (need about 12.7 / 15.2 GB) | 18.7 / 16.4 | | | | | |

Sejong with accumulation x8, stages on the board (median ms): front-end 31.4, lookup 253.1, fits and vote 104.1, groups
96.7, count check 13.6: the lookup holds half of the time.

### 4.5 Block 3: speed options (NCLT, own map, x8, (A); each option off alone)

| row | single scan: median / 90% | difference to all options | accumulation: median / 90% | difference |
|---|---|---|---|---|
| all options on | 187.5 / 225.4 | - | 569.1 / 624.2 | - |
| `fast_nms` off | 195.5 / 233.1 | +8.0 | 576.9 / 631.3 | +7.8 |
| `lmrule_only` off | 191.0 / 228.7 | +3.5 | 573.1 / 627.8 | +4.0 |
| `lm_counts` off | 188.3 / 226.4 | +0.8 | 570.3 / 624.7 | +1.1 |
| `regroup_f32` off | 292.8 / 391.8 | **+105.3** | 1,018.9 / 1,161.8 | **+449.8** |
| `fit_once` off | 205.0 / 253.5 | +17.5 | 644.2 / 708.0 | +75.0 |
| `overlap` off | 194.1 / 232.6 | +6.6 | 575.7 / 630.9 | +6.6 |
| `views_one_wait` off | - (no earlier views) | - | 570.2 / 624.1 | +1.1 |
| wait mode "blocking sync" (`--sched 4`), all options on | 188.0 / 227.4 | +0.5 | 569.9 / 624.5 | +0.8 |

Every option saves time on the board; `regroup_f32` most (float64 is slow on this GPU), then `fit_once`. The blocking
wait mode gives no gain. Every option row gives the answers of the all-options row of the board in 400 of 400 queries
(the options do not change answers, docs/runtime_cuda.md section 10.4).

### 4.6 Power (board input `VDD_IN`, tegrastats every 500 ms)

Idle before the rows 4.8-5.0 W (desktop on). Mean power during the row, and energy per query (mean power x median
time):

| row | KITTI 13 | NCLT 2012-05-26 | MulRan Riverside03 |
|---|---|---|---|
| ours single scan (A) x8 | 6.9 W, 0.90 J | 7.7 W, 1.44 J | 7.4 W, 1.15 J |
| ours single scan (A) f32 | 6.8 W, 0.80 J | 8.1 W, 1.23 J | 7.6 W, 0.97 J |
| ours accumulation (A) x8 | 7.7 W, 2.30 J | 8.5 W, 4.84 J | 8.2 W, 3.56 J |
| ours accumulation (A) f32 | 8.2 W, 1.84 J | 9.5 W, 3.96 J | 9.1 W, 2.85 J |
| BEVPlace++ | 10.3 W, 1.11 J | 10.8 W, 1.10 J | 10.9 W, 1.07 J |
| Scan Context | 6.9 W, 0.16 J | 6.9 W, 0.12 J | 6.8 W, 0.12 J |

Block 2: 6.7-12.4 W and 0.79-8.19 J per query (the form without stored descriptors at 300 km the highest). GPU use
during the rows of ours 54-82%, of BEVPlace++ 58-59%. Ours draws less power than BEVPlace++ but runs longer: with f32
the energy per query of the single scan is below BEVPlace++ on KITTI and MulRan and above it on NCLT. Every row:
`chain/tables_jetson.md`, section "Power".

### 4.7 Identity check (board against the workstation reference rows)

| rows | equal answers of 400 | live landmarks equal of 400 | answers equal where the landmarks are equal | rule A same of 400 | largest pose difference of answers accepted on both |
|---|---|---|---|---|---|
| KITTI 13 block 1, (A) / (B) | 136-137 / 207-214 | 85 / 137 | 85 of 85 / 137 of 137 | 400 (single; accumulation without rule A) | 0.020 m / 0.06 deg |
| NCLT block 1, (A) / (B) | 178-185 / 206-208 | 155 / 189 | 155 of 155 / 189 of 189 | 397-399 | 1.21 m / 5.84 deg (accumulation (B)) |
| MulRan block 1, (A) / (B) | 171-180 / 206-211 | 146 / 169 | 146 of 146 / 169 of 169 | 393-398 | 0.22 m / 0.68 deg |
| k13 block 2 (own, 100 km) | 110-130 | 76 | 76 of 76 | 399-400 | 0.029 m |
| n0526 block 2 (own, 100, 300 km) | 177-180 | 152 | 152 of 152 | 393-398 | 0.76 m |
| Sejong (accumulation, single) | 232-242 | 210 | 210 of 210 | 398-399 | 0.024 m |
| BEVPlace++ (pose within 1e-6 m) | 365 / 373 / 374 | - | - | - | largest pose difference of all queries: 1.46 m (KITTI), 17.2 m (NCLT), 1.0 m (MulRan) |
| Scan Context | 400 / 400 / 400 | - | - | - | - |

- The engine on the board gives the workstation's answers: in every row, every query whose live landmarks equal the
  workstation's has the workstation's answer (poses within 1e-6 m; the largest difference is 3e-14 m).
- The landmarks differ because the OpenCV corner step (Harris response and 3 x 3 maxima, front-end (A)) runs on the
  board's Arm cores with another order of float operations: 1-3 corners per scan move by one pixel (0.15 m, 0.21 m on
  the diagonal); the objects are equal. (B) computes the corners on the GPU; its corners also differ from the
  workstation's in some scans (189 of 400 NCLT scans equal). The live (A) landmarks of the board against the stored
  landmark cache (which the workstation's (A) reproduces): equal in the same scans (KITTI 85, NCLT 155, MulRan 146, k13
  76, n0526 152, Sejong 210 of 400).
- With other landmarks the top pose of a query can change, mostly for queries without an accepted answer; the answers
  accepted on both machines agree within 0.03 m on KITTI and Sejong, 0.22 m on MulRan and 1.46 m / 5.0 deg on NCLT.
- BEVPlace++: 365-374 of 400 poses within 1e-6 m (its network and RANSAC on another GPU; not examined further).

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

## 7. Not done, what did not work

- n0526 at 1,000 km, every form, single scan and accumulation (6 rows): skipped by rule J4 (section 4.3); the board's
  memory (15.3 GB, 11.3 GB available after the desktop and the memory held below the process level) does not hold the
  1,000 km map with the 3 GB margin in any form.
- Block 4 (section 5) and block 5 (section 6).
- Front-end (A) is not bit-identical on the board (one-pixel corner shifts of the OpenCV corner step on Arm, section
  4.7); reproducing OpenCV's x86 operation order on the board was not attempted. The engine was not run on the
  exported workstation landmarks (that would have checked the engine alone on all 400 queries; the queries with equal
  landmarks check it on 76-210 per set).
- The cause of the board's memory that is held below the process level (13.0 GB available at 19:46, 11.3 GB at 06:12
  with 1.2 GB in processes) was not examined (no sudo, no system change).
- No change under `src/`; no portability fix was needed (the board's Python 3.10, numpy 1.26, torch 2.8, CuPy 13.6 run
  the chain unchanged; the plan `warm` compiled and ran every kernel of the final design first).

## Commands

    # workstation (worktree; data of the main checkout)
    scripts/jetson/chain_ws.sh export chain_export.py                     # inputs -> data/work/demos/jetson/chain/in
    scripts/jetson/chain_ws.sh export chain_export.py --sets b1_nclt,b1_mulran --add-rule
    scripts/jetson/chain_ws.sh export chain_export.py --sets b4_sejong,b5_n0526a
    scripts/jetson/chain_ws_all.sh b1 b2                                   # reference rows -> chain/ws
    scripts/jetson/acc8_ws.sh kitti nclt mulran sejong n0526a n0526b        # timed workstation rows -> chain/acc8
    W="env WORK_ROOT=/home/leonard/git/ellipse-recog/data/work uv run python"
    $W scripts/jetson/chain_compare.py --ws-check                          # reference rows against the stored rows
    $W scripts/jetson/chain_plan.py copy; $W scripts/jetson/chain_plan.py plan
    # board (2026-12-11/12)
    export JETSON_SSH_OPTS="-o HostName=10.160.72.237 -o HostKeyAlias=10.160.72.189" CHAIN_DEADLINE="2026-12-13 20:00"
    scripts/jetson/chain_board.sh state                                    # power mode, clocks, load, memory, disk
    scripts/jetson/chain_board.sh code; scripts/jetson/chain_board.sh plans
    for st in base n0526_j100 k13_100 n0526_jm300; do scripts/jetson/chain_board.sh data $st; done
    ssh -o BatchMode=yes -o ConnectTimeout=10 $JETSON_SSH_OPTS jetson 'cd ~/ellipse-recog-bench && . venv/bin/activate &&
        cd repo_chain && WORK_ROOT=$HOME/ellipse-recog-bench/work_chain python scripts/jetson/chain_bench.py probe --fix'
    scripts/jetson/chain_board.sh start warm                               # prints the pid of the chain
    scripts/jetson/chain_board.sh wait <pid>; scripts/jetson/chain_board.sh fetch
    scripts/jetson/chain_board.sh start b1                                 # then wait, fetch
    cat plan_b2.tsv plan_n0526_j100.tsv plan_k13_100.tsv plan_n0526_jm300.tsv plan_b3.tsv plan_acc8.tsv > plan_main.tsv
    scripts/jetson/chain_board.sh plans; scripts/jetson/chain_board.sh start main
    scripts/jetson/chain_board.sh start tj1000b                            # 1,000 km rows with the board-based needs
    for st in k13_100 n0526_j100 n0526_jm300; do scripts/jetson/chain_board.sh clean $st; done
    $W scripts/jetson/chain_compare.py                                     # identity, tables -> chain/tables_jetson.md
