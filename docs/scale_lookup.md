# Time per query against map size: profile and levers (agent "scale", 2026-12-06/07)

Branch `scale-lookup` (from `nclt-diagnosis`). Development data only. Code: [bench.py](../scripts/scale_lookup/bench.py),
[analyze.py](../scripts/scale_lookup/analyze.py), [queue.sh](../scripts/scale_lookup/queue.sh); engine options in
[backend_tri.py](../src/ellipse_recog/gpu/backend_tri.py), [lookup_inplace.cu](../src/ellipse_recog/gpu/cuda/lookup_inplace.cu),
[lookup_inplace.py](../src/ellipse_recog/gpu/lookup_inplace.py), [ours_gpu.py](../src/ellipse_recog/methods/ours_gpu.py),
[lmrule_kernels.py](../src/ellipse_recog/gpu/lmrule_kernels.py). Outputs: `data/work/demos/scale_lookup/` (main
checkout).

## Answer

- **Cause of the growth.** The in-place lookup reads every map triple in the 32 cells (1.6 m) around each probe. The
  probes per query are fixed (1,024 query triples, about 1,600 good orderings), but the cells fill linearly with the map:
  at 100 km the median query reads 46 times (KITTI 13) and 23 times (NCLT) more map triples than at its own map, and the
  lookup is 85-93% of the engine time. The later stages are bounded by the cap of 4 M candidates; that cap, not the
  chance votes, is what loses the answers of U at 100 km (it drops the candidates of the query triples late in the list).
- **Lever that works: a cap of map triples per lookup cell, read evenly spread (K = 8,192).** It bounds the reads per
  probe independently of the map. @@ANSWER_NUMBERS@@
- **What did not reach the target:** fixed budgets (rarest first, subsampling, small caps) lose answers at every size;
  the anytime form and the smaller caps add single wrong places because the frozen count-rule pair has a margin of 2;
  a smaller radius alone is still linear on the 1.6 m cells.
- **Memory:** the 300 km map exceeded 10 GB because the count-rule grid held a dense table over the bounding box of the
  joint map (+5.9 GB at 100 km). With occupied cells only (exact) the host peak at 100 km is 2.0 GB (was 7.4 GB).

## 1. Size bench (task 1)

- **Query sets (development only).** `k13`: KITTI 13 in the stage-1 form of docs/kitti_baselines.md 1.1 (map = frames
  0-1416 as 2 m keyframes, 1.4 km; queries = 1,000 frames evenly spread over 1617-3280; SemanticKITTI poses; 390
  positives within 5 m of a map frame). `n0526`: NCLT 2012-05-26 (one query per 1 m, 1,000 evenly spread) against the
  2012-01-15 map (7.5 km of 2 m keyframes; 901 positives).
- **Distractors.** The landmark parts of the map-size study (`mapsize/parts/ours_u_*`, built with the query data set's
  sensor values), in the study's placement: `kitti00/all` for k13 (no KITTI part), `nclt0204/all` for n0526 (no NCLT
  part). Steps own, 10, 30, 100 km. n0526 reuses the study's joint maps (own map = 2012-01-15); k13 has its own joint
  maps (own map of 13 + the same parts). Steps x10, x30, x100 = the distractor parts only (the study's maps): every answer
  is false. 300 km (n0526): the parts of the 100 km step and mirrored copies of them (y -> -y in the part's frame, own yaw
  and place; a mirror image has no true match), joined without rebuilding the engine caches (the triple descriptor
  changes only the sign of its across-component under the mirror; `bench.union2`).
- **Method U** as docs/unified_method.md: `ours_u_car` (KITTI) and `ours_u_nclt` (NCLT) of
  `configs/lidar_benchmarks/unified.toml`; the frozen pair (theta, delta) of `unified_frozen.json` (KITTI 41.75 / 25,
  NCLT 27.75 / 2), applied after the run as in the study. Query landmarks from the method's landmark cache (the front-end
  does not depend on the map; all times are engine + decision).
- **Two forms** (docs/unified_method.md): (1) positives (map entry within 5 m): right by place (5 m) / by pose (2 m,
  5 deg), W = answers on positives beyond 5 m; (2) all queries: found (2 m, 5 deg) / near / wrong (> 15 m); distractor
  = an answer outside the own-map box + 500 m (a wrong place in a distractor part). Out-of-map answers: steps x<km>.
  Oracle numbers (ground truth) are labelled.
- **Time.** Median engine + decision time per query (`_localize_vote`, wall clock), stage times from CUDA events. The GPU
  was shared with other agents' jobs during the exploration runs, so those times vary by up to 2 times between runs;
  the counts (map tuples read, candidates) do not depend on the load. Section 6 gives times under the exclusive lock.
- **Member room.** U as configured repeats a query when the members of its 50 groups exceed the room of the member
  tables (2,048): at the own NCLT map 1,000 of 1,000 queries ran twice (161 ms against 60 ms). The existing option
  `member_cap` = 65,536 removes the repeat and gives the same answers (1,000 of 1,000 equal on both own maps). Every
  lever row below has it; "U" rows give both times.

## 2. Profile (task 2)

### 2.1 Stages of U at the own map and at 100 km

Median ms per stage (CUDA events; one run of the back-end, so the repeated run of U as configured is in the column
"whole call" only), median counts. U as configured (no member room).

| query set, step | map triples | pool | lookup | fit + vote bins | vote | members | regroup | groups | count rule | whole call | query triples | probes | map tuples read | candidates (before the cap) | vote bins | repeated runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k13, own (1.4 km) | 1.08 M | 0.29 | 4.15 | 1.57 | 0.43 | 0.07 | 0.40 | 0.29 | 1.54 | 25.1 | 1,024 | 1,515 | 8.3 M | 0.19 M | 0.18 M | 584 of 1,000 |
| k13, 100 km (101 km) | 85.3 M | 0.25 | 114.3 | 4.99 | 0.65 | 0.99 | 9.24 | 0.34 | 1.36 | 369.1 | 1,024 | 1,515 | 385 M | 7.0 M | 5.0 M | 914 |
| n0526, own (7.5 km) | 4.56 M | 2.30 | 35.6 | 6.76 | 0.58 | 0.42 | 5.99 | 0.25 | 5.09 | 160.6 | 1,024 | 1,703 | 73 M | 1.65 M | 1.44 M | 1,000 |
| n0526, 100 km (108 km) | 120.8 M | 0.30 | 351.5 | 5.51 | 0.67 | 1.00 | 10.25 | 0.26 | 1.21 | 1,022.5 | 1,024 | 1,703 | 1,700 M | 37 M | 5.4 M | 987 |

With the member room (same answers): k13 13.4 -> 138.1 ms, n0526 59.8 -> 402.4 ms (whole call, median).

@@LAWS@@

### 2.2 Cause of the growth

- **The lookup reads every map triple in the 32 lookup cells around each probe, and the cells fill linearly with the
  map.** The number of probes is fixed by the query (the 1,024 query triples of the cap, 1,500-1,700 good orderings),
  but the occupancy of the cells they hit grows with the map: the occupancy weighted by triples is 1,866 (k13 own) and
  127,479 (k13 100 km), 5,552 and 140,556 (n0526). Map triples read per query: x46 (k13) and x23 (n0526) for x79 and x26
  map triples. The lookup is 31% (k13) and 60% (n0526) of one back-end run at the own map and 85% and 93% at 100 km.
- **Fits, votes, members and regroup grow with the candidates, but the cap of 4 million candidates stops them.** At
  100 km the median query has 7.0 M (k13) and 37 M (n0526) candidates, so these stages run on the first 4 M only. The
  regroup (every candidate against the 50 group poses) is the largest of them (9-10 ms).
- **The cap is the cause of most answers lost at 100 km, not the chance votes.** It keeps the first 4 M candidates in
  probe order, so the query triples late in the list do not vote. The true group falls from 636 to 480 votes (k13,
  median, oracle) and from 580 to 272 (n0526). Any lever that brings the candidates below the cap finds more than U at
  100 km (section 3).
- **Chance votes per pose bin stay about constant (lead's point 1 holds; point 2 does not).** Votes of the best stored
  group more than 15 m from the truth (oracle, positives): k13 82 -> 126 (90th percentile 188 -> 240) for x70 map;
  n0526 with the radius 0.5 m (no cap reached) 39 -> 48 (83 -> 88) for x14 map. The true group has 2-5 times the votes
  of the best false one (k13 636 against 82; n0526 141 against 39 at 0.5 m), not 1,000 against 1-3: the best false
  groups are structured look-alikes inside the own map (shifted along a road or a corridor), not chance votes.
- **Landmark type.** k13: object-only triples are 52% of the query triples but read 21-22% of the map tuples; corner-only
  triples 12% read 26-29%, mixed triples 36% read 47-49%. A triple with a top-view corner reads 2.5 to 5 times more map
  tuples than an object triple: the corner triples crowd the cells. n0526: 95% of the query triples hold a corner (5%
  objects only), and they read 95% of the map tuples (in proportion). The growth law is the same for all types (the
  shares at 100 km equal those at the own map); the corners set the constant.
- **Count rule (test2).** 1.2-5.1 ms per query, independent of the map size (45 poses, the map landmarks within 3 m).

### 2.3 Memory

Host memory (resident set, GB) after each step of the map load, n0526 at 100 km (120.8 M map triples, 3.1 M map
objects), before and after the change below; GPU memory of the run.

| step of the load | before: after the step (peak) | after the change |
|---|---|---|
| process with the libraries | 0.81 | 0.81 |
| landmark map | 1.13 | 1.12 |
| engine cache (objects in RAM, triples as memory maps) | 1.20 | 1.20 |
| back-end (layout file uploaded in chunks, count grid) | 1.25 (1.40) | 1.24 (1.39) |
| warm-up | 1.37 (1.42) | 1.37 (1.42) |
| chance table, map views | 1.46 (1.97) | 1.46 (1.97) |
| count-rule grid (`LmGrid`) | **3.71 (7.36)** | **1.61 (1.97)** |

- **Why 300 km exceeded 10 GB.** The count-rule grid of the option `lmrule` (U's decision) held a dense table of x, y cells
  of 1.5 m over the bounding box of the whole map (int64 counts on the host, int32 starts on the GPU). Its size grows
  with the area of the box, not with the map: the parts of the study lie in rows 200 km wide with 5 km gaps, so the
  box of the 100 km map is already about 2 x 10^8 cells (+5.9 GB at its peak). The 300 km maps have more rows, and the
  study's runs `x300` (distractors only, all parts built) were killed in the load after 3 minutes; the runs `300` died
  earlier, while one large part landmark map was built in the same process (building, not querying). The cell index
  `a * ny + b` is also an int32 and would overflow beyond 2^31 cells.
- **Change (exact):** `LmGrid` keeps only the occupied cells (sorted keys, binary search in a twin kernel
  `lm_near_sparse`) when the dense table would exceed 2^26 cells; same cells, same landmarks, same order. Check: 200 of
  200 queries at 100 km give the same answer, score and lead as the dense table (run `member=65536_sp`); random test of 9 x 300
  assignments equal. Small maps keep the dense table.
- GPU at 100 km: map 1.1-1.6 GB resident (12 bytes per map triple in the layout, objects in float64), peak 1.4-2.0 GB.
@@M300@@

## 3. Levers (task 3), one at a time

All options are off by default (engine `extra`, method `scale_anytime`); with them off every answer is the reference
one (U and U with the statistics option: 30 of 30 and 1,000 of 1,000 equal; member room: 1,000 of 1,000 equal on both
own maps). Every row has the member room. Cells: found / near / wrong / distractor answers, median ms (shared GPU),
median map tuples read per query. Reference U: k13 441 / 0 / 0 / 0 at the own map, 407 / 0 / 0 / 0 at 100 km; n0526
796 / 0 / 0 / 0 and 602 / 0 / 0 / 0.

@@LEVERTABLE@@

### 3.1 Reading of the levers

- **a. Rarest first (probe budget).** Query triples in the order of the map tuples their lookup cells hold (smallest
  first) until a budget of map tuples read. At the same budget it beats the pool order (largest span first) and a fixed
  random order (n0526 own, 10^7: 734 against 661 and 676 found). But a fixed budget loses at every size (n0526 own
  734 and 775 found at 10^7 and 3 x 10^7 against 796). Per bucket (probe, cell; `bucket_budget`) it is about equal
  (k13 100 km: 405 at 3 x 10^7 against 409). The anytime form (budgets 10^7, 3 x 10^7, then all; stop at the frozen
  pair) finds more than U (n0526 100 km 649, k13 417) at 44-75 ms median, but its 90th percentile is that of U (the
  undecided queries run every step), and some forms give a new wrong place (k13 own: 1; k13 100 km with the bucket
  budget: 1; n0526 own on the 0.5 m grid: 1): every step is one more chance to accept, and the frozen pair was set for
  one decision per query.
- **b. Plain subsampling.** Keeping half of the query triples (or all object triples, a quarter of the corner triples,
  half of the mixed ones) halves the reads and keeps the linear law: n0526 own 774 and 757 found, 100 km 616 and 613
  (more than U at 100 km only because fewer candidates reach the cap). Query objects only on the U map: k13 359 and
  350 found; n0526 4 (the frozen pair needs the corners).
- **c. Cap per lookup cell.** A cell with more than K map triples is read at K entries spread evenly over the cell
  (`cell_cap`, in the kernel; the map is not changed). It bounds the reads per probe by 32 K, independent of the map.
  It is the best lever at equal reads: n0526 100 km at 2.5 x 10^7 reads 552 found (budget at 3 x 10^7: 522). K = 4,096:
  n0526 own 793 / 2 / 0 / 0, 100 km 663 / 0 / 0 / 0 (U: 602) at 28.6 ms against 402 ms. Small K gives distractor
  answers (n0526 100 km: K = 256 and 512: 2 each, K = 2,048: 1): a look-alike in a distractor part wins when the true
  group loses votes (one case: count 251, test2 score 28.25 against theta 27.75; U ranked it lower). The stop-list form
  (skip cells above S, `cell_skip`) is weaker than thinning (k13 100 km S = 4,000: 402; S = 1,000: 344).
- **d. Match radius.** Candidates fall with about the fifth power of the radius, true matches less: n0526 own 778 /
  773 / 722 found at 0.5 / 0.6 / 0.4 m (U 796), k13 435 / 441 / 431. At 100 km the smaller radius finds more than U (n0526
  695 at 0.5 m, k13 415), because the candidates fall below the cap. On the 0.8 m grid the reads fall only 2 times (the
  cells stay 1.6 m), so the time stays linear (285 ms). A grid of the radius (cells 1.0 m, layout file per radius,
  `--hash-radius 0.5`) reads 3.4 times less (107 ms, the same pairs). The radius with the cell cap on the 1.6 m grid
  fails (n0526 100 km 465-530 found): the cap thins entries that lie mostly outside the smaller ball; on the 1.0 m grid
  it works (below). Two-pass forms are the anytime rows of the 0.5 m grid (wrong place at the own map, see a).
- **e. List length and corner cap.** 8 or 16 groups save little time (the lookup dominates) and lose answers (n0526
  100 km 518 / 553 against 602; own 748 / 774 against 796). The count rule costs 1.2-5 ms per query at every size. The
  strongest 64 top-view corners per query lose half of the NCLT answers (399 against 796); the frozen pair needs the
  corners.
- **f. Two levels (region counts, then the pose vote in the best regions).** Not built: it saves only the stages after
  the lookup (fits, votes, members, regroup: 7-15% of U at 100 km, 4-6 ms under the cell cap), not the lookup that
  causes the growth.
- **Other levers found.** (1) The member room (`member_cap`, existing): 2.4-2.7 times faster at every size, same answers.
  (2) The candidate cap of 4 M is what loses answers at 100 km (section 2.2). (3) The count-rule grid (section 2.3).

## 4. Time and found against map size (one table per variant)

@@SIZE_TABLES@@

## 5. Best design and the target (task 4)

**Design to freeze: U + cell cap K = 8,192 (`engine.extra.cell_cap = 8192`) + member room 65,536.** Nothing else
changes: the same map, hash radius 0.8 m, query triples, vote, list of 50 groups, count rule and frozen pair. One
value for both data sets. Each probe reads at most 8,192 map triples per lookup cell, spread evenly over the cell, so the
reads per query are bounded by the probes (fixed by the query) and K, not by the map.

Why K = 8,192 and not less: at 100 km, K = 4,096 gives one wrong place (k13: a query 50 m from the map; test2 score
43.25 against theta 41.75) and K = 2,048 one distractor answer (n0526); K = 8,192 gives none on both sets, at the own
map, at 100 km and in the out-of-map run. The single wrong answers of the smaller caps sit just above theta: the frozen
pair has a margin of 2 over the largest negative of its calibration, so any change of the votes can move one look-alike
over it. This is a limit of the decision, not of the lookup; it is the reason to stay close to U's candidates (large K).

@@TARGET@@

## 6. Times under the exclusive GPU lock

@@EXCL@@

## 7. What failed, not done

- **Fixed budgets (a, b, small K) lose answers at every size**, also at the own map, and the loss grows with the map
  (n0526 at 3 x 10^7 map tuples: 775 own, 522 at 100 km). The votes are not as redundant as assumed: the true group has
  2-5 times the votes of the best false group, not hundreds of times.
- **The anytime form** finds the most answers at a low median time, but it adds single wrong places (three of its forms,
  one wrong each), and its slow tail is U's time for every query that is not decided (out-of-map queries: all of them).
- **A smaller radius on the 1.6 m cells with a cell cap** fails (the cap thins entries outside the smaller ball).
- **The strongest-N corner cap and a shorter list** cost answers and save little time.
- **Two-level vote (f)** not built (it does not touch the lookup).
- **Not done:** the out-of-map run at 300 km (the union cache of a distractor-only 300 km map needs 23 GB more disk; the
  cache budget is 60 GB); 500 km and more (32 GB of union cache on disk for 500 km); the 0.5 m grid at 300 km; a decision
  with a margin that depends on the chance level of the map (follow-up 1 of docs/unified_method.md), which would remove
  the single wrong answers of the smaller caps and of the anytime form.

## 8. Changes to the engine and the lookup (all options off by default)

| File | Change | With the option off |
|---|---|---|
| `gpu/cuda/lookup_inplace.cu` | `ip_pass`, `ip_count`, `ip_write`: arguments `ccap` (read at most ccap entries of a cell, spread evenly: st + floor(i n / ccap)) and `cskip` (do not read a cell with more than cskip entries); SUB = 0 only. New kernel `ip_occ` (map tuples per bucket, no radius test). | 0 = the reference loop (same entries, same order) |
| `gpu/lookup_inplace.py` | `InplaceGrid.candidates(..., ccap, radius, cskip)`; `radius` = a smaller test radius on the same cells (radius test and box pruning); `occupancy()`. | defaults give the reference call |
| `gpu/backend_tri.py` | `run_compact`: `_scale_select` before the lookup (options `probe_budget`, `probe_order`, `probe_keep`, `bucket_budget`, `cell_skip`, `scale_stats`), `cell_cap` and `test_radius` passed to the lookup; statistics `SCALE_STATS` (map tuples read, per query triple type; candidates per type). | no option set: `good` unchanged, no extra kernel, no extra transfer |
| `core/engine.py` | the new keys in `EXTRA` (all None / False). | - |
| `methods/ours_gpu.py` | `scale_anytime` (steps of the options, stop at theta / delta of the count rule); `lm_tag` per query for the type options. | not set: `_localize_vote` = the reference path |
| `gpu/lmrule_kernels.py` | `LmGrid` keeps the occupied cells only (kernel `lm_near_sparse`) when the dense table would exceed 2^26 cells. | exact: the same results (checked); small maps keep the dense table |

The tuple hash itself (descriptor, ordering rule, map triples, stop list) is not changed. Known limit of `ccap`: the twin
mask of an ordering (S2) tests an earlier ordering of the same query triple against the same map triple without the
thinning of that ordering's cell, so a vote can be dropped in rare cases (two orderings of one triple in different
crowded cells hitting the same map triple).

## 9. Commands

    export WORK_ROOT=<main checkout>/data/work
    B="scripts/tools/mem_run.sh 12 env -u PYTHONPATH OMP_NUM_THREADS=4 taskset -c 0-4 scripts/tools/gpu_lock.sh shared uv run python scripts/scale_lookup/bench.py"
    $B prep --qset k13; $B prep --qset n0526                 # query frames, landmark caches, evaluation files
    $B maps --qset k13 --steps 10,30,100                      # own map of 13 and the joint maps (n0526: the study's)
    $B maps --qset n0526 --steps m300                         # 300 km: the 100 km parts and mirrored copies
    $B objmaps --qset k13 --steps 10,30,100                   # objects-only maps (also n0526)
    $B run --qset n0526 --step 100 --variants Us,member=65536,member=65536+ccap=4096
    $B run --qset n0526 --step 100 --variants member=65536+ccap=4096 --hash-radius 0.5 --tag _g05
    scripts/scale_lookup/queue.sh                             # the job list of data/scale_lookup_queue.txt, one at a time
    uv run python scripts/scale_lookup/analyze.py levers --steps own,100,x100 --variants @<file>
    uv run python scripts/scale_lookup/analyze.py stages --variant Us; ... laws --variant member=65536+ccap=4096

Variant names: `+`-joined keys: `member=N` (member room), `ccap=K`, `skip=S`, `budget=B` (+ `order=rare|span|random`),
`bb=B` (bucket budget), `keep=o/c/m`, `r=R` (test radius), `G=N` (list), `qcap=N`, `tv=N` (strongest corners), `obj`
(query objects only), `norule` (no count rule), `any=b1/b2/..`, `anyb=..`, `anyc=c@b/..`, `anyx=c1024r0.5/..` (anytime
steps).
