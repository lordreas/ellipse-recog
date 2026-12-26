# Run time of the final design with the third test F (2026-12-26)

Question: how much time does the third test F add to the final design, single scan and accumulated query, on the
query samples of the stored run-time table? Measurement only: no change under `src/`, no threshold changed, no
stored row changed.

Commands:

```
scripts/proof/runtime_f.sh                                                  # timed runs, one set at a time
env -u PYTHONPATH .venv/bin/python scripts/proof/runtime_f.py table          # statistics and answer check
```

Rows, logs, quiet-machine records and `table.json`: `/media/leonard/T9/ellipse-recog/runtime_f/`.

## 1. Terms

- **Two tests**: the final design of [map_null.md](../map_null.md) sections 13 and 15: answer if S >= 3 and G >= 3.
  S and G: evidence of the count and of the lead of the pick against the map's wrong-place statistics.
- **Three tests (+ F)**: in addition F >= 3.7, F the Fisher combination of the count evidence and the object-only
  count o of the pick ([map_null.md](../map_null.md) section 17, [final_design_f.md](../final_design_f.md)).
- **Single scan** (`ours_uf`) and **accumulated query** (`ours_ufa`, the scan plus earlier scans every 10 m back to
  60 m, placed by the stored scan-to-scan odometry, files `rel.*`).
- **Whole call**: one `localize` call of the method, from the query landmarks or the query scan in memory to the
  answer pose of the engine (`wall_s`).
- **Front-end**: landmarks of the query scan (`frontend_wall_s`). **Engine**: the rest of the call (`backend_s`):
  triples, lookup, fits and vote, groups, assembly of the earlier views (accumulated query), and the stage **pick and
  count** (`lmrule_s`: the count check at 0.3 m on the 5 strongest candidates and the pick among them).
- **Map rule**: S, G (and F) from the map statistics, which are loaded with the map (`map_statistics.decide`,
  `decide_f`). The stored rows applied it offline; here it is timed after the call.
- **Total**: whole call + map rule.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth / no answer.
- **Idle share**: the `id` column of `vmstat 5 3` (the two 5 s samples; the first line is the mean since boot).

## 2. Where F costs time

F adds two things to a query (commit 02f6ed6d):

1. In the engine: `LmGrid.assign` counts the assigned offsets within 0.3 m once more over the query objects only
   (one `count_nonzero` on the GPU and its copy to the host), and `lmrules.object_excess` turns the counts into o.
   Both are inside the stage pick and count.
2. In the map rule: the tail of the map views' object count and the Fisher combination (a few scalar operations).

## 3. Protocol

Matched to the stored table of [paper_tables.md](../paper_tables.md) section 10 (sources: map_null.md 13.1 and 15.1;
the time rows recounted in [numbers.md](numbers.md) 1.11).

| Item | Stored rows (2026-12-09) | Here (2026-12-26) |
|---|---|---|
| Query sample | evenly spread queries (`--sample` of `xs.py`, `lc.py`, `run_kitti.py`) | the frames of the stored `*_time` rows, the same for both methods |
| Sets | KITTI global localisation (00, 02, 05, 06, 08; 421 queries), KITTI loop closure (00; 400), MulRan loop closure (KAIST01; 400), MulRan across sessions (DCC02 200 + Riverside02 200), NCLT (6 sessions; 402), Sejong02 (400) | same |
| Maps | the stored maps on disk; loop closure: block maps built before the timed queries of each block | same maps (`map_null.FIXED_MAPS`); loop closure: the block maps built again by `lc.block_map` (same reuse rule), deleted after use |
| Passes | one timed call per query after the map load | four passes per map: two, three, three, two; per query the mean of its two passes of a mode |
| Statistic | median and 90 % value over the queries | same |
| Queries without a map (first blocks of loop closure) | in the median with a time of about 1 us (no call) | in the median with time 0 (no call) |
| Machine | exclusive GPU lock, memory limit 10 GB, `OMP_NUM_THREADS=4` (job.sh) | exclusive GPU lock (`gpu_lock.sh exclusive`), `mem_run.sh 10`, `OMP_NUM_THREADS=4`, cores 0-5 |
| Reading inside the call | see section 6 | none: landmark files read into memory before the passes; NCLT single scan: the scan read before the pass |

Front-end, as in the stored rows: NCLT single scan extracts the objects of the scan in the call (processor
extractor `objects_topview`). On the other sets and in every accumulated query the stored rows took the landmarks
from the landmark cache; here they come from memory. So the front-end is 0.001 ms there.

Engine of the two-test design today: the current engine with the one count line of `LmGrid.assign` from before
02f6ed6d and without `object_excess`. The script builds it from the current source by replacing that line, so the
rest of the function is the same (`scripts/proof/runtime_f.py`, `_two_assign`). No file under `src/` is changed.

Rows that come from cache reads are checked:

- 0 scan reads and 0 landmark reads in timed calls on every set: the counters `scan_reads_in_calls` = 0, and the
  single-scan front-end is at most 0.006 ms on the loop-closure sets.
- The loop-closure runs count 18,735 (KITTI 00) and 60,014 (KAIST01) extractor reads. These come from the map
  builds of the blocks, outside the timed calls.
- The 22 landmark files the probe did not find on KITTI 00 are frames 1-125. They are needed only by the 18 queries
  of blocks 0-1, which have no map and make no call, here and in the stored rows.

## 4. Results

Median / 90 % value, ms. Columns "two" and "three" are today's runs. "F cost" is the median over the queries of the
per-query difference three - two of the total (the paired difference; the difference of two medians is less
stable). Queries in brackets: queries without a map, inside the medians of the whole call and the total.

**Single scan, whole call and total**

| Set | queries (no map) | stored whole call | two: whole call | three: whole call | two: total | three: total | F cost, total |
|---|---|---|---|---|---|---|---|
| KITTI global localisation | 421 (0) | 5.07 / 7.84 | 4.43 / 6.46 | 4.45 / 6.41 | 4.47 / 6.49 | 4.51 / 6.47 | +0.056 (+1.2 %) |
| KITTI loop closure (00) | 400 (18) | 4.98 / 6.56 | 4.72 / 6.40 | 4.71 / 6.34 | 4.76 / 6.44 | 4.77 / 6.39 | +0.048 (+1.0 %) |
| MulRan loop closure (KAIST01) | 400 (48) | 4.52 / 5.53 | 3.98 / 4.98 | 3.91 / 4.80 | 4.02 / 5.01 | 3.97 / 4.86 | +0.028 (+0.7 %) |
| MulRan across sessions | 400 (0) | 6.01 / 9.49 | 4.81 / 6.46 | 4.87 / 6.53 | 4.84 / 6.49 | 4.93 / 6.59 | +0.075 (+1.6 %) |
| NCLT | 402 (0) | 37.17 / 60.58 | 38.68 / 60.78 | 37.97 / 60.09 | 38.71 / 60.82 | 38.04 / 60.15 | -0.456 (-1.2 %) |
| MulRan Sejong | 400 (0) | 6.39 / 8.64 | 5.48 / 7.55 | 5.51 / 7.54 | 5.51 / 7.58 | 5.56 / 7.60 | +0.044 (+0.8 %) |

**Accumulated query, whole call and total**

| Set | queries (no map) | stored whole call | two: whole call | three: whole call | two: total | three: total | F cost, total |
|---|---|---|---|---|---|---|---|
| KITTI global localisation | 421 (0) | 23.93 / 35.56 | 9.01 / 14.22 | 9.08 / 14.27 | 9.04 / 14.25 | 9.14 / 14.32 | +0.092 (+1.0 %) |
| KITTI loop closure (00) | 400 (18) | 14.07 / 18.70 | 9.89 / 13.66 | 9.86 / 13.65 | 9.92 / 13.69 | 9.92 / 13.72 | +0.041 (+0.4 %) |
| MulRan loop closure (KAIST01) | 400 (48) | 25.27 / 29.45 | 8.94 / 11.15 | 8.86 / 11.11 | 8.97 / 11.18 | 8.92 / 11.16 | +0.030 (+0.3 %) |
| MulRan across sessions | 400 (0) | 27.99 / 34.60 | 12.04 / 18.65 | 12.04 / 19.06 | 12.07 / 18.68 | 12.09 / 19.12 | +0.025 (+0.2 %) |
| NCLT | 402 (0) | 34.61 / 40.36 | 17.23 / 20.19 | 17.25 / 20.20 | 17.26 / 20.22 | 17.31 / 20.26 | +0.076 (+0.4 %) |
| MulRan Sejong | 400 (0) | 29.40 / 36.39 | 16.26 / 20.48 | 16.35 / 20.57 | 16.29 / 20.52 | 16.41 / 20.63 | +0.070 (+0.4 %) |

The stored accumulated whole calls are not comparable with today's: they contain file reads (section 6). Compare the
engine column below.

**Stages, median ms** (each stage its own median, so stages do not add up; map rule in microseconds; "-": not in
the stored rows; paired differences as above)

| Set, row | stored front-end (t_desc) | front-end two / three | stored engine | engine two | engine three | engine, F cost | stored pick and count | pick and count two | three | pick and count, F cost | map rule two (us) | map rule three (us) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KITTI global loc., single | 5.91 | 0.00 / 0.00 | 4.52 | 4.24 | 4.26 | +0.034 | - | 0.63 | 0.67 | +0.040 | 32 | 55 |
| KITTI loop closure, single | 4.95 | 0.00 / 0.00 | 4.56 | 4.62 | 4.60 | +0.024 | - | 0.64 | 0.67 | +0.035 | 32 | 55 |
| MulRan loop closure, single | 5.23 | 0.00 / 0.00 | 4.14 | 3.88 | 3.80 | +0.009 | - | 0.65 | 0.67 | +0.031 | 33 | 56 |
| MulRan across sessions, single | 4.54 | 0.00 / 0.00 | 4.75 | 4.62 | 4.68 | +0.049 | 0.72 | 0.70 | 0.75 | +0.044 | 31 | 55 |
| NCLT, single | 31.15 | 31.72 / 31.18 | 6.06 | 6.29 | 6.18 | -0.062 | 0.74 | 0.77 | 0.80 | +0.019 | 40 | 65 |
| MulRan Sejong, single | 3.43 | 0.00 / 0.00 | 5.89 | 5.29 | 5.31 | +0.021 | 0.58 | 0.56 | 0.60 | +0.036 | 32 | 56 |
| KITTI global loc., accumulated | - | 0.00 / 0.00 | 9.63 | 8.63 | 8.69 | +0.063 | - | 1.23 | 1.28 | +0.054 | 32 | 56 |
| KITTI loop closure, accumulated | - | 0.00 / 0.00 | 9.51 | 9.63 | 9.64 | +0.027 | - | 1.17 | 1.22 | +0.043 | 33 | 56 |
| MulRan loop closure, accumulated | - | 0.00 / 0.00 | 9.72 | 8.84 | 8.79 | +0.019 | - | 1.52 | 1.56 | +0.044 | 33 | 56 |
| MulRan across sessions, accumulated | - | 0.00 / 0.00 | 12.47 | 11.59 | 11.62 | +0.005 | 1.71 | 1.60 | 1.65 | +0.046 | 32 | 55 |
| NCLT, accumulated | - | 0.00 / 0.00 | 18.85 | 16.82 | 16.84 | +0.052 | 1.10 | 1.03 | 1.08 | +0.049 | 32 | 56 |
| MulRan Sejong, accumulated | - | 0.00 / 0.00 | 16.86 | 15.88 | 15.93 | +0.050 | 1.25 | 1.14 | 1.18 | +0.044 | 32 | 56 |

**Cost of F without the front-end**: paired difference of engine + map rule, median over the queries (25 % / 75 %
values of the difference), and its share of today's two-test engine + map rule:

| Set | single scan | accumulated query |
|---|---|---|
| KITTI global localisation | +0.057 ms (+1.3 %; +0.024 / +0.079) | +0.085 ms (+1.0 %; +0.029 / +0.161) |
| KITTI loop closure (00) | +0.047 ms (+1.0 %; +0.001 / +0.071) | +0.050 ms (+0.5 %; -0.034 / +0.100) |
| MulRan loop closure (KAIST01) | +0.031 ms (+0.8 %; -0.106 / +0.059) | +0.038 ms (+0.4 %; -0.037 / +0.090) |
| MulRan across sessions | +0.073 ms (+1.6 %; +0.053 / +0.096) | +0.028 ms (+0.2 %; -0.049 / +0.096) |
| NCLT | -0.036 ms (-0.6 %; -0.160 / +0.080) | +0.075 ms (+0.4 %; -0.022 / +0.138) |
| MulRan Sejong | +0.045 ms (+0.8 %; +0.005 / +0.074) | +0.073 ms (+0.5 %; +0.020 / +0.146) |

Reading:

- F adds 0.03-0.09 ms per query: about 0.02-0.05 ms in the stage pick and count (the second count and its copy)
  and 0.023 ms in the map rule (55 against 32 us). This is 0.2-1.6 % of the total. It is smaller than the
  spread of the per-query differences on most sets.
- NCLT single scan: the paired difference of the total is -0.46 ms, which is the noise of the processor front-end
  (31.7 against 31.2 ms in the two pass pairs). Without the front-end the difference is -0.04 ms, inside the
  spread (25 % / 75 % values -0.16 / +0.08 ms).
- Today's two-test single-scan whole call is 0.3-1.2 ms below the stored one on the five sets with cached
  landmarks: the stored call read the landmark file (0.25 ms median), and the engine is 0.13-0.60 ms faster today
  on four of these sets (0.06 ms slower on KITTI loop closure). NCLT single-scan engine: 0.23 ms slower today.
  Accumulated engine: 0.9-2.0 ms faster today on five sets, 0.12 ms slower on KITTI loop closure.
- The run-time table with F: single scan 4.0-5.6 ms (NCLT 38 ms with the processor front-end), accumulated query
  8.9-17.3 ms (total, median), from landmarks in memory.

## 5. Answers of the timed runs

Every timed call (every pass and mode) is compared with the stored rows of the same query: the pick, the count s,
the lead g and the answer position against the stored time rows. The decision and o (three tests) are compared with
the rows of final_design_f.md section 3 (`data/work/demos/final_f/rows/<set>_<method>3.parquet`; stored odometry).

| Set | Row | calls compared | different | labels, two tests (found / near / wrong / refused) | labels, three tests |
|---|---|---|---|---|---|
| KITTI global localisation | single | 1,684 | 0 | 141 / 0 / 0 / 280 | 141 / 0 / 0 / 280 |
| KITTI global localisation | accumulated | 1,684 | 0 | 160 / 1 / 0 / 260 | 160 / 1 / 0 / 260 |
| KITTI loop closure (00) | single | 1,600 | 0 | 88 / 0 / 0 / 312 | 88 / 0 / 0 / 312 |
| KITTI loop closure (00) | accumulated | 1,600 | 0 | 95 / 0 / 0 / 305 | 95 / 0 / 0 / 305 |
| MulRan loop closure (KAIST01) | single | 1,600 | 0 | 191 / 0 / 0 / 209 | 191 / 0 / 0 / 209 |
| MulRan loop closure (KAIST01) | accumulated | 1,600 | 0 | 196 / 2 / 0 / 202 | 196 / 2 / 0 / 202 |
| MulRan across sessions | single | 1,600 | 0 | 133 / 187 / 0 / 80 | 133 / 187 / 0 / 80 |
| MulRan across sessions | accumulated | 1,600 | 0 | 129 / 195 / 0 / 76 | 129 / 195 / 0 / 76 |
| NCLT | single | 1,608 | 0 | 288 / 7 / 0 / 107 | 285 / 6 / 0 / 111 |
| NCLT | accumulated | 1,608 | 0 | 319 / 23 / 0 / 60 | 317 / 23 / 0 / 62 |
| MulRan Sejong | single | 1,600 | 0 | 209 / 41 / 0 / 150 | 208 / 41 / 0 / 151 |
| MulRan Sejong | accumulated | 1,600 | 0 | 227 / 47 / 0 / 126 | 227 / 47 / 0 / 126 |

19,384 calls, 0 different (largest difference of s, g and o: 0; of the position: 6e-14 m). The labels are those of
the stored rows of these queries. So every timing above comes from runs that answer as the stored rows.

## 6. Limits of the stored run-time table (from its rows)

- **Front-end on KITTI and MulRan was a cache read.** In the stored single-scan rows of KITTI and of the three
  MulRan sets, the front-end read the landmark file of the scan (`frontend_wall_s` 0.25 ms median). The column
  `t_desc` (3.4-5.9 ms) is the extraction time stored in that file when it was first made, not a time of the timed
  run. The stored whole call (4.5-6.4 ms) therefore does not contain an extraction. Only NCLT extracted in the
  call (31 ms, processor).
- **Scan reads inside the stored accumulated whole call.** `lc.Accum.query` calls `D.scan` for every earlier view
  inside the timed call (the scan is read even when its landmark file exists), and the landmark files are read
  there too. The scans are on the NAS. The stored accumulated whole call minus the stored engine is 4.6 ms
  (KITTI loop closure), 12.5 ms (Sejong), 14.3 ms (KITTI global localisation), 15.5 ms (MulRan across sessions),
  15.6 ms (KAIST01) and 15.7 ms (NCLT). The stored accumulated whole calls (14.1-34.6 ms) are mostly engine plus
  reading; today's runs without reading give 8.9-17.3 ms.
- **Rows without a call inside the stored medians.** On the loop-closure sets the first blocks have no map: 18 of
  400 KITTI 00 queries and 48 of 400 KAIST01 queries make no call and enter the median with about 1 us. This
  lowers the stored medians of the whole call. Today's medians of the whole call and the total keep this rule (time
  0); the engine and stage medians are over the queries with a call only, stored and today.

## 7. Quiet machine

Records before and after each timed run (`logs/quiet.log`): idle share of the two vmstat samples, GPU use. On every
record the only other GPU process was DaVinci Resolve with 1,742 MiB and the GPU at 0-1 %. The user had VS Code
(the language server took about one core at times) and Chrome open. Runs with an idle sample under 85 % were run
again; the first runs are kept as `rows/<set>.try1.jsonl` and are not reported.

| Run | before: idle (%), GPU | after: idle (%), GPU | reported |
|---|---|---|---|
| Sejong, first (08:41) | 90, 86; 0 %, 2,917 MiB | 87, 81; 0 %, 2,940 MiB | no (81) |
| KITTI global localisation (08:42) | 92, 88; 0 %, 2,924 MiB | 89, 89; 0 %, 2,906 MiB | yes |
| MulRan across sessions, first (08:43) | 83, 80; 0 %, 2,955 MiB | 78, 90; 0 %, 2,929 MiB | no |
| NCLT (08:44) | 92, 91; 0 %, 2,928 MiB | 87, 87; 0 %, 2,945 MiB | yes |
| KITTI loop closure, first (08:47) | 80, 90; 0 %, 2,932 MiB | 88, 85; 0 %, 2,925 MiB | no (80) |
| MulRan loop closure (08:58) | 89, 92; 0 %, 2,951 MiB | 90, 90; 0 %, 2,912 MiB | yes |
| Sejong, second (09:27) | 90, 87; 0 %, 2,924 MiB | 87, 86; 0 %, 2,937 MiB | yes |
| MulRan across sessions, second (09:29) | 89, 89; 1 %, 2,933 MiB | 90, 92; 0 %, 2,931 MiB | yes |
| KITTI loop closure, second (09:30) | 90, 87; 0 %, 2,942 MiB | 90, 90; 0 %, 2,916 MiB | yes |

The load average (2.4-2.6 during the runs) is not used as a signal.

## 8. Limits

- Only the car test sets of the stored table were timed. Not timed: forests (shared-lock times in the stored
  table), the Road Trip, the Jetson board, and the joint maps to 1,000 km.
- The front-end is not timed again where the landmarks come from the cache (all sets except NCLT single scan).
  F does not change the front-end. The current GPU front-end of the car sets is not part of this table.
- The KITTI and MulRan block maps of loop closure were built again for the run. They give the stored answers on
  every timed query (section 5).
- The cost of F is near the noise of one pass: the paired differences have 25 % / 75 % values that include 0 on
  half of the rows. The medians are positive on 11 of 12 rows; the exception is NCLT single scan, whose front-end
  runs on the processor.
- The map rule is timed with Python and numpy on one query (31-65 us); on the robot it is a few scalar operations.
