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
- **Lever that works: a cap of map triples per lookup cell, read evenly spread (K = 4,096; option `cell_cap`).** It
  bounds the reads per probe independently of the map, and it keeps more answers than U at 100 km because the
  candidates stay below U's cap. At 100 km: KITTI 13 418 found against U's 407, NCLT 663 against 602; map triples read
  per query 74 M and 90 M against 385 M and 1,700 M; no out-of-map answer (U: 1 on NCLT); 18.9 and 22.6 ms per query against U's 303.5 and 766.6 ms (exclusive GPU; U at its own map 11.1 and 68.1 ms). At 300 km
  (NCLT): 569 found against U's 476, 98 M reads against 5,000 M. Reads follow km^0.2 (NCLT, 8-308 km) to km^0.5 (KITTI,
  1-101 km) with a bound of about 32 K per probe; U follows the map (km^0.9-1.2).
- **Target not fully reached:** one new wrong place on KITTI 13 at 100 km (a query 50 m from the map, at a look-alike
  that U itself scores above theta at the own map). Every cap value and every anytime form gives one or two such single
  answers somewhere in the bench; they come from the margin of the frozen count-rule pair (2 above its largest
  negative), not from the lookup.
- **Levers that failed:** fixed budgets (rarest first, plain subsampling, small caps) lose answers at every size; the
  anytime form adds single wrong places and keeps U's time for undecided queries; a smaller radius stays linear on the
  1.6 m cells and gives 3 out-of-map answers (NCLT, 0.5 m); shorter lists and a corner cap lose answers.
- **Memory:** the 300 km map exceeded 10 GB because the count-rule grid held a dense table over the bounding box of the
  joint map (+5.9 GB at 100 km). With occupied cells only (exact) the host peak at 100 km is 2.0 GB (was 7.4 GB).

## 1. Size bench (task 1)

- **Query sets (development only).** `k13`: KITTI 13 in the stage-1 form of docs/kitti_baselines.md 1.1 (map = frames
  0-1416 as 2 m keyframes, 1.2 km of path; queries = 1,000 frames evenly spread over 1617-3280; SemanticKITTI poses; 390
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
| k13, own (1.2 km) | 1.08 M | 0.29 | 4.15 | 1.57 | 0.43 | 0.07 | 0.40 | 0.29 | 1.54 | 25.1 | 1,024 | 1,515 | 8.3 M | 0.19 M | 0.18 M | 584 of 1,000 |
| k13, 100 km (101 km) | 85.3 M | 0.25 | 114.3 | 4.99 | 0.65 | 0.99 | 9.24 | 0.34 | 1.36 | 369.1 | 1,024 | 1,515 | 385 M | 7.0 M | 5.0 M | 914 |
| n0526, own (7.5 km) | 4.56 M | 2.30 | 35.6 | 6.76 | 0.58 | 0.42 | 5.99 | 0.25 | 5.09 | 160.6 | 1,024 | 1,703 | 73 M | 1.65 M | 1.44 M | 1,000 |
| n0526, 100 km (108 km) | 120.8 M | 0.30 | 351.5 | 5.51 | 0.67 | 1.00 | 10.25 | 0.26 | 1.21 | 1,022.5 | 1,024 | 1,703 | 1,700 M | 37 M | 5.4 M | 987 |

With the member room (same answers): k13 13.4 -> 138.1 ms, n0526 59.8 -> 402.4 ms (whole call, median).

**Scaling law per stage** (log-log slope of the median against the map km; U with the member room; own, 10, 30,
100 km; k13 / n0526):

| quantity | k13 | n0526 | law |
|---|---|---|---|
| map triples | +0.99 | +1.23 | the map |
| map tuples read by the lookup | +0.86 | +1.18 | proportional to the map triples |
| lookup time | +0.82 | +0.85 | linear in the reads |
| candidates (before the cap) | +0.81 | +1.16 | proportional to the map triples |
| fit + vote bins, vote, groups | +0.37, +0.10, +0.03 (flat from 30 km) | -0.11, +0.05, 0.00 | bounded by the cap of 4 M candidates |
| regroup | +0.74 (flat from 30 km) | +0.12 | bounded by the cap |
| count rule, pool, descriptors | about 0 | about 0 | constant (query only) |
| whole call | +0.57 | +0.64 | lookup term (linear) plus a constant |

The stage that grows is the lookup, and only the lookup: its time is proportional to the map tuples read, and these
are proportional to the map triples (the cells fill linearly; occupancy weighted by triples x68 / x25).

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
  with the area of the box, not with the map: the parts of the study lie in rows up to 200 km wide with 5 km gaps, so
  the box of the NCLT 100 km map is 131 x 7.9 km = 4.6 x 10^8 cells (+5.9 GB at its peak). The 300 km maps have more
  rows (about 2 x 10^9 cells, 16 GB and more; the mirrored 300 km map of this bench, 203 x 319 km, would need 2.9 x
  10^10 cells). The study's runs `x300` (distractors only, all parts built) were killed after 3 minutes without a log
  line, which fits this step of the load; the runs `300` died earlier, in the same process, while a large part map was
  built (KITTI: a landmark map of more than 8,600 keyframes) or after the last part (NCLT). The cell index `a * ny + b`
  is also an int32 and overflows beyond 2^31 cells.
- **Change (exact):** `LmGrid` keeps only the occupied cells (sorted keys, binary search in a twin kernel
  `lm_near_sparse`) when the dense table would exceed 2^26 cells; same cells, same landmarks, same order. Check: 200 of
  200 queries at 100 km give the same answer, score and lead as the dense table (run `member=65536_sp`); random test of 9 x 300
  assignments equal. Small maps keep the dense table.
- GPU at 100 km: map 1.1-1.6 GB resident (12 bytes per map triple in the layout, objects in float64), peak 1.4-2.0 GB.
- **300 km (n0526, 353 M map triples, 9.1 M map objects) runs within the rule:** host 2.5 GB after the load, GPU 4.6 GB
  resident (map). The next host limit is the map build, not the query: writing the layout file of the 300 km map
  (`layout_cache.build_layout`) sorts the 353 M cell keys on the host (8.1 GB peak, 226 s); it grows with the map triples
  (23 bytes per triple), so a map of about 400 km or more needs that sort on the GPU or in chunks. The union cache of the
  300 km map is 19 GB on disk (40 bytes per triple in the float64 descriptors that only the layout build reads).

## 3. Levers (task 3), one at a time

All options are off by default (engine `extra`, method `scale_anytime`); with them off every answer is the reference
one (U and U with the statistics option: 30 of 30 and 1,000 of 1,000 equal; member room: 1,000 of 1,000 equal on both
own maps). Every row has the member room. Cells: found / near / wrong / distractor answers, median ms (shared GPU),
median map tuples read per query. Reference U: k13 441 / 0 / 0 / 0 at the own map, 407 / 0 / 0 / 0 at 100 km; n0526
796 / 0 / 0 / 0 and 602 / 0 / 0 / 0.

**k13** (KITTI 13)

| variant | own: found / near / wrong / distractor, ms, read | 100: found / near / wrong / distractor, ms, read | x100: answers, ms |
|---|---|---|---|
| Us | 441 / 0 / 0 / 0, 26.1, 8.3e+06 | 407 / 0 / 0 / 0, 369.5, 3.8e+08 | - |
| member=65536 | 441 / 0 / 0 / 0, 13.4, 8.3e+06 | 407 / 0 / 0 / 0, 138.1, 3.8e+08 | 0, 277.8 |
| member=65536+budget=1e7 | 435 / 0 / 1 / 0, 8.6, 8.3e+06 | 387 / 0 / 0 / 0, 9.0, 1e+07 | - |
| member=65536+budget=3e7 | 441 / 0 / 0 / 0, 8.4, 8.3e+06 | 409 / 0 / 0 / 0, 15.7, 3e+07 | - |
| member=65536+bb=1e7 | - | 395 / 0 / 0 / 0, 6.5, 1e+07 | - |
| member=65536+bb=3e7 | - | 405 / 0 / 0 / 0, 10.6, 3e+07 | - |
| member=65536+any=1e7/3e7/0 | 443 / 0 / 1 / 0, 17.0, 8.3e+06 | 417 / 0 / 0 / 0, 75.1, 1.4e+08 | 0, 348.5 |
| member=65536+any=1e7/3e7/1e8 | - | 417 / 0 / 0 / 0, 50.3, 1e+08 | - |
| member=65536+anyb=1e7/3e7/1e8 | - | 418 / 0 / 1 / 0, 41.8, 1e+08 | - |
| member=65536+keep=1/0.25/0.5 | 442 / 0 / 0 / 0, 6.8, 4.3e+06 | 414 / 0 / 0 / 0, 111.3, 2e+08 | - |
| member=65536+keep=0.5/0.5/0.5 | 437 / 0 / 0 / 0, 7.0, 4e+06 | - | - |
| member=65536+obj | 359 / 0 / 0 / 0, 4.8, 1.8e+06 | 350 / 0 / 0 / 0, 32.1, 9.4e+07 | - |
| member=65536+ccap=256 | 440 / 0 / 0 / 0, 15.4, 2.9e+06 | 361 / 0 / 0 / 0, 7.2, 6.4e+06 | - |
| member=65536+ccap=512 | 445 / 0 / 0 / 0, 17.1, 4.2e+06 | 392 / 0 / 0 / 0, 8.6, 1.2e+07 | - |
| member=65536+ccap=1024 | 444 / 0 / 0 / 0, 16.3, 5.7e+06 | 404 / 0 / 0 / 0, 10.6, 2.3e+07 | - |
| member=65536+ccap=2048 | 447 / 0 / 0 / 0, 7.3, 7e+06 | 416 / 0 / 0 / 0, 35.2, 4.3e+07 | - |
| member=65536+ccap=4096 | 443 / 0 / 0 / 0, 6.6, 8.1e+06 | 418 / 0 / 1 / 0, 49.1, 7.4e+07 | 0, 26.4 |
| member=65536+ccap=8192 | 441 / 0 / 0 / 0, 6.8, 8.3e+06 | 419 / 0 / 0 / 0, 28.9, 1.2e+08 | 0, 84.0 |
| member=65536+anyx=c1024/c4096 | 449 / 0 / 0 / 0, 8.9, 6.7e+06 | 419 / 0 / 1 / 0, 24.7, 6.2e+07 | 0, 114.3 |
| member=65536+skip=1000 | - | 344 / 0 / 0 / 0, 4.3, 2.4e+06 | - |
| member=65536+skip=4000 | - | 402 / 0 / 0 / 0, 8.1, 1.8e+07 | - |
| member=65536+r=0.6 | 441 / 0 / 0 / 0, 7.0, 5.3e+06 | 418 / 0 / 0 / 0, 109.4, 2.3e+08 | - |
| member=65536+r=0.5 | 435 / 0 / 0 / 0, 6.2, 4e+06 | 415 / 0 / 0 / 0, 92.5, 1.7e+08 | 0, 205.0 |
| member=65536+r=0.4 | 431 / 0 / 0 / 0, 5.4, 3.1e+06 | - | - |
| member=65536+r=0.5+ccap=2048 | - | 395 / 0 / 0 / 0, 24.7, 1.8e+07 | - |
| member=65536+r=0.5+ccap=4096 | - | 408 / 0 / 0 / 0, 9.7, 3.1e+07 | - |
| member=65536_g05 | 435 / 0 / 0 / 0, 4.7, 1.3e+06 | 415 / 0 / 0 / 0, 28.4, 5.3e+07 | - |
| member=65536+ccap=4096_g05 | 435 / 0 / 0 / 0, 4.6, 1.3e+06 | 413 / 0 / 0 / 0, 12.4, 3.3e+07 | - |
| member=65536+anyx=c1024/c4096_g05 | 437 / 0 / 0 / 0, 7.1, 1.3e+06 | 419 / 0 / 0 / 0, 15.9, 1.9e+07 | - |
| member=65536+G=8 | 426 / 0 / 0 / 0, 7.3, 8.3e+06 | 387 / 0 / 0 / 0, 123.4, 3.8e+08 | - |
| member=65536+G=16 | 432 / 0 / 0 / 0, 7.4, 8.3e+06 | 394 / 0 / 0 / 0, 124.4, 3.8e+08 | - |
| member=65536+tv=64 | 421 / 0 / 0 / 0, 5.5, 2.7e+06 | - | - |

**n0526** (NCLT 2012-05-26)

| variant | own: found / near / wrong / distractor, ms, read | 100: found / near / wrong / distractor, ms, read | x100: answers, ms |
|---|---|---|---|
| Us | 796 / 0 / 0 / 0, 160.8, 7.3e+07 | 602 / 0 / 0 / 0, 1023.0, 1.7e+09 | - |
| member=65536 | 796 / 0 / 0 / 0, 59.8, 7.3e+07 | 602 / 0 / 0 / 0, 402.4, 1.7e+09 | 1, 575.5 |
| member=65536+budget=1e7 | 734 / 1 / 0 / 0, 9.2, 1e+07 | 404 / 0 / 0 / 0, 12.8, 9.9e+06 | - |
| member=65536+budget=3e7 | 775 / 1 / 0 / 0, 16.5, 3e+07 | 522 / 0 / 0 / 0, 21.8, 3e+07 | - |
| member=65536+bb=1e7 | - | 435 / 0 / 0 / 1, 8.3, 1e+07 | - |
| member=65536+bb=3e7 | - | 548 / 0 / 0 / 0, 13.2, 3e+07 | - |
| member=65536+any=1e7/3e7/0 | 812 / 2 / 0 / 0, 11.9, 1e+07 | 649 / 0 / 0 / 0, 44.3, 3e+07 | 1, 776.8 |
| member=65536+any=1e7/3e7/1e8 | - | 652 / 0 / 0 / 0, 34.1, 3e+07 | - |
| member=65536+anyb=1e7/3e7/1e8 | - | 652 / 0 / 0 / 1, 20.9, 3e+07 | - |
| member=65536+keep=1/0.25/0.5 | 757 / 0 / 0 / 0, 21.0, 3e+07 | 613 / 1 / 0 / 0, 300.3, 7.1e+08 | - |
| member=65536+keep=0.5/0.5/0.5 | 774 / 0 / 0 / 0, 23.6, 3.6e+07 | 616 / 0 / 0 / 0, 324.9, 8.5e+08 | - |
| member=65536+obj | 4 / 0 / 0 / 0, 13.2, 1.3e+07 | 4 / 0 / 0 / 0, 260.4, 3.2e+08 | - |
| member=65536+ccap=256 | 724 / 1 / 0 / 0, 5.9, 5.6e+06 | 377 / 1 / 0 / 2, 8.9, 6.6e+06 | - |
| member=65536+ccap=512 | 761 / 0 / 0 / 0, 7.1, 1e+07 | 478 / 2 / 0 / 2, 7.8, 1.3e+07 | - |
| member=65536+ccap=1024 | 781 / 3 / 0 / 0, 9.2, 1.8e+07 | 552 / 1 / 0 / 0, 10.2, 2.5e+07 | - |
| member=65536+ccap=2048 | 793 / 2 / 0 / 0, 14.0, 2.9e+07 | 630 / 4 / 0 / 1, 17.9, 4.8e+07 | - |
| member=65536+ccap=4096 | 793 / 2 / 0 / 0, 18.4, 4.5e+07 | 663 / 0 / 0 / 0, 28.6, 9e+07 | 0, 68.3 |
| member=65536+ccap=8192 | 791 / 0 / 0 / 0, 22.1, 5.9e+07 | 701 / 2 / 0 / 0, 39.1, 1.7e+08 | 0, 105.6 |
| member=65536+anyx=c1024/c4096 | 810 / 3 / 0 / 0, 8.0, 1.9e+07 | 683 / 1 / 0 / 0, 9.6, 2.7e+07 | 1, 109.5 |
| member=65536+skip=1000 | - | 226 / 2 / 0 / 1, 15.0, 1.2e+06 | - |
| member=65536+skip=4000 | - | 415 / 0 / 0 / 0, 21.6, 8.8e+06 | - |
| member=65536+r=0.6 | 773 / 2 / 0 / 0, 21.0, 4.6e+07 | 663 / 0 / 0 / 0, 283.4, 1.1e+09 | - |
| member=65536+r=0.5 | 778 / 2 / 0 / 0, 18.4, 3.5e+07 | 695 / 0 / 0 / 0, 285.5, 8.3e+08 | 3, 634.7 |
| member=65536+r=0.4 | 722 / 3 / 0 / 0, 16.3, 2.6e+07 | 665 / 1 / 0 / 1, 242.9, 6.2e+08 | - |
| member=65536+r=0.5+ccap=2048 | 738 / 0 / 1 / 0, 8.6, 1.3e+07 | 465 / 2 / 0 / 0, 9.9, 2.1e+07 | - |
| member=65536+r=0.5+ccap=4096 | 758 / 3 / 0 / 0, 10.9, 2.1e+07 | 530 / 2 / 0 / 0, 14.4, 3.9e+07 | - |
| member=65536_g05 | 778 / 2 / 0 / 0, 9.7, 1.1e+07 | 695 / 0 / 0 / 0, 107.3, 2.5e+08 | - |
| member=65536+ccap=4096_g05 | 776 / 2 / 0 / 0, 8.8, 1.1e+07 | 676 / 0 / 0 / 0, 21.9, 6.4e+07 | - |
| member=65536+anyx=c1024/c4096_g05 | 789 / 3 / 1 / 0, 8.2, 8.6e+06 | 692 / 2 / 0 / 0, 12.4, 2.3e+07 | - |
| member=65536+G=8 | 748 / 0 / 0 / 0, 29.1, 7.3e+07 | 518 / 0 / 0 / 0, 276.7, 1.7e+09 | - |
| member=65536+G=16 | 774 / 0 / 0 / 0, 29.9, 7.3e+07 | 553 / 0 / 0 / 0, 277.3, 1.7e+09 | - |
| member=65536+tv=64 | 399 / 0 / 0 / 0, 25.1, 4.8e+07 | 310 / 0 / 0 / 0, 232.6, 1.1e+09 | - |

Rows with _g05: grid of radius 0.5 m (cells 1.0 m). "-" = not run.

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
  n0526 own 793 / 2 / 0 / 0, 100 km 663 / 0 / 0 / 0 (U: 602) at 22.6 ms against 285 ms (exclusive). Small K gives distractor
  answers (n0526 100 km: K = 256 and 512: 2 each, K = 2,048: 1): a look-alike in a distractor part wins when the true
  group loses votes (one case: count 251, test2 score 28.25 against theta 27.75; U ranked it lower). The stop-list form
  (skip cells above S, `cell_skip`) is weaker than thinning (k13 100 km S = 4,000: 402; S = 1,000: 344).
- **d. Match radius.** Candidates fall with about the fifth power of the radius, true matches less: n0526 own 778 /
  773 / 722 found at 0.5 / 0.6 / 0.4 m (U 796), k13 435 / 441 / 431. At 100 km the smaller radius finds more than U (n0526
  695 at 0.5 m, k13 415), because the candidates fall below the cap. On the 0.8 m grid the reads fall only 2 times (the
  cells stay 1.6 m), so the time stays linear (285 ms). A grid of the radius (cells 1.0 m, layout file per radius,
  `--hash-radius 0.5`) reads 3.4 times less (107 ms, the same pairs). The radius with the cell cap on the 1.6 m grid
  fails (n0526 100 km 465-530 found): the cap thins entries that lie mostly outside the smaller ball. On the 1.0 m grid
  the cap works (K = 4,096: n0526 676 and k13 413 found at 100 km, 0 wrong), but the radius of 0.5 m costs answers at the
  own map (n0526 776 against 796) and gives 3 out-of-map answers at x100 on NCLT (U: 1). Two-pass forms are the anytime
  rows of the 0.5 m grid (a wrong place at the own map, see a).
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

Times: shared GPU (other agents' jobs; the same variant differs by up to 2-3 times between runs, see section 6 for the
exclusive lock). "Us" = U as configured; "member=65536" = U with the member room (same answers); "ccap=K" = the
cell cap with the member room. Steps x100: distractors only. m300: NCLT only (the 100 km parts and mirrored copies).

**Us, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 1 | 1.1 M | 441 / 0 / 0 / 0 | 388 / 388 (0) |  | 26.1 / 62.7 | 8.3e+06 | 1.9e+05 |
| 10 | 11 | 8.6 M | 430 / 0 / 0 / 0 | 387 / 387 (0) |  | 102.1 / 224.6 | 4.6e+07 | 8.5e+05 |
| 30 | 31 | 25.7 M | 424 / 0 / 0 / 0 | 387 / 387 (0) |  | 263.0 / 505.8 | 1.2e+08 | 2.2e+06 |
| 100 | 101 | 85.3 M | 407 / 0 / 0 / 0 | 385 / 385 (0) |  | 369.5 / 647.7 | 3.8e+08 | 7e+06 |

**Us, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 8 | 4.6 M | 796 / 0 / 0 / 0 | 766 / 766 (0) |  | 160.8 / 250.8 | 7.3e+07 | 1.7e+06 |
| 10 | 18 | 13.8 M | 770 / 0 / 0 / 0 | 740 / 740 (0) |  | 405.1 / 548.6 | 2.1e+08 | 4.8e+06 |
| 30 | 38 | 36.6 M | 709 / 0 / 0 / 0 | 681 / 681 (0) |  | 643.9 / 889.9 | 5.2e+08 | 1.1e+07 |
| 100 | 108 | 120.8 M | 602 / 0 / 0 / 0 | 577 / 577 (0) |  | 1023.0 / 1665.1 | 1.7e+09 | 3.7e+07 |

**member=65536, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 1 | 1.1 M | 441 / 0 / 0 / 0 | 388 / 388 (0) |  | 13.4 / 24.6 | 8.3e+06 | 1.9e+05 |
| 10 | 11 | 8.6 M | 430 / 0 / 0 / 0 | 387 / 387 (0) |  | 51.8 / 99.2 | 4.6e+07 | 8.5e+05 |
| 30 | 31 | 25.7 M | 424 / 0 / 0 / 0 | 387 / 387 (0) |  | 121.2 / 200.4 | 1.2e+08 | 2.2e+06 |
| 100 | 101 | 85.3 M | 407 / 0 / 0 / 0 | 385 / 385 (0) |  | 138.1 / 249.6 | 3.8e+08 | 7e+06 |
| x100 | 100 | 84.2 M |  |  | 0 | 277.8 / 451.2 | 3.8e+08 | 6.8e+06 |

**member=65536, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 8 | 4.6 M | 796 / 0 / 0 / 0 | 766 / 766 (0) |  | 59.8 / 89.7 | 7.3e+07 | 1.7e+06 |
| 10 | 18 | 13.8 M | 770 / 0 / 0 / 0 | 740 / 740 (0) |  | 151.3 / 198.3 | 2.1e+08 | 4.8e+06 |
| 30 | 38 | 36.6 M | 709 / 0 / 0 / 0 | 681 / 681 (0) |  | 110.2 / 152.3 | 5.2e+08 | 1.1e+07 |
| 100 | 108 | 120.8 M | 602 / 0 / 0 / 0 | 577 / 577 (0) |  | 402.4 / 697.9 | 1.7e+09 | 3.7e+07 |
| m300 | 308 | 353.3 M | 476 / 0 / 0 / 0 | 456 / 456 (0) |  | 1477.3 / 2552.2 | 5e+09 | 1.1e+08 |
| x100 | 100 | 116.3 M |  |  | 1 | 575.5 / 879.8 | 1.6e+09 | 3.5e+07 |

**member=65536+ccap=4096, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 1 | 1.1 M | 443 / 0 / 0 / 0 | 389 / 389 (0) |  | 6.6 / 9.0 | 8.1e+06 | 1.8e+05 |
| 10 | 11 | 8.6 M | 429 / 0 / 0 / 0 | 388 / 388 (0) |  | 14.8 / 51.9 | 3e+07 | 4.8e+05 |
| 30 | 31 | 25.7 M | 428 / 0 / 0 / 0 | 388 / 388 (0) |  | 52.2 / 61.1 | 4.9e+07 | 6.9e+05 |
| 100 | 101 | 85.3 M | 418 / 0 / 1 / 0 | 388 / 388 (0) |  | 49.1 / 58.8 | 7.4e+07 | 9.7e+05 |
| x100 | 100 | 84.2 M |  |  | 0 | 26.4 / 68.6 | 7.3e+07 | 9.6e+05 |

**member=65536+ccap=4096, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 8 | 4.6 M | 793 / 2 / 0 / 0 | 765 / 764 (1) |  | 18.4 / 26.4 | 4.5e+07 | 8.6e+05 |
| 10 | 18 | 13.8 M | 778 / 2 / 0 / 0 | 752 / 750 (0) |  | 68.1 / 84.2 | 6.6e+07 | 1.2e+06 |
| 30 | 38 | 36.6 M | 738 / 2 / 0 / 0 | 712 / 710 (0) |  | 21.0 / 25.8 | 7.7e+07 | 1.2e+06 |
| 100 | 108 | 120.8 M | 663 / 0 / 0 / 0 | 637 / 637 (0) |  | 28.6 / 33.9 | 9e+07 | 1.4e+06 |
| m300 | 308 | 353.3 M | 569 / 0 / 0 / 0 | 543 / 543 (0) |  | 55.8 / 72.5 | 9.8e+07 | 1.5e+06 |
| x100 | 100 | 116.3 M |  |  | 0 | 68.3 / 79.3 | 8.9e+07 | 1.3e+06 |

**member=65536+ccap=8192, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 1 | 1.1 M | 441 / 0 / 0 / 0 | 388 / 388 (0) |  | 6.8 / 9.8 | 8.3e+06 | 1.9e+05 |
| 10 | 11 | 8.6 M | 429 / 0 / 0 / 0 | 388 / 388 (0) |  | 19.3 / 55.2 | 3.9e+07 | 6.5e+05 |
| 30 | 31 | 25.7 M | 425 / 0 / 1 / 0 | 388 / 388 (0) |  | 56.3 / 81.7 | 7.1e+07 | 1e+06 |
| 100 | 101 | 85.3 M | 419 / 0 / 0 / 0 | 388 / 388 (0) |  | 28.9 / 36.6 | 1.2e+08 | 1.6e+06 |
| x100 | 100 | 84.2 M |  |  | 0 | 84.0 / 104.3 | 1.2e+08 | 1.6e+06 |

**member=65536+ccap=8192, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| own | 8 | 4.6 M | 791 / 0 / 0 / 0 | 762 / 762 (0) |  | 22.1 / 37.7 | 5.9e+07 | 1.2e+06 |
| 10 | 18 | 13.8 M | 785 / 0 / 0 / 0 | 755 / 755 (0) |  | 88.6 / 115.9 | 1.1e+08 | 2e+06 |
| 30 | 38 | 36.6 M | 757 / 3 / 1 / 0 | 729 / 728 (3) |  | 34.4 / 43.5 | 1.3e+08 | 2.1e+06 |
| 100 | 108 | 120.8 M | 701 / 2 / 0 / 0 | 675 / 674 (1) |  | 39.1 / 46.4 | 1.7e+08 | 2.5e+06 |
| m300 | 308 | 353.3 M | 626 / 0 / 0 / 0 | 601 / 601 (0) |  | 126.8 / 175.5 | 1.9e+08 | 2.8e+06 |
| x100 | 100 | 116.3 M |  |  | 0 | 105.6 / 125.0 | 1.6e+08 | 2.5e+06 |

**U with objects only and the old vote-rule variant** (task 2): the objects-only maps (every part made objects-only and
the map triples formed again among the objects of each view, then the stop list; `bench.py objmaps`), query objects
only. "obj" = U's engine, list of 50 and count rule with the frozen pair of the data set (the NCLT pair needs the
corners: 9 found); "obj+G=8+norule" = the vote-rule variant (list of 8, the decision without a line: ratio 3 and the
bound 0.01; not the frozen ratio threshold of the test tables). Times on the shared GPU during a busy period (the own-map
objects-only run took 4.8 ms in an earlier run).

**member=65536+obj, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| o_own | 1 | 0.5 M | 375 / 0 / 0 / 0 | 367 / 367 (0) |  | 20.4 / 29.3 | 2.1e+06 | 2.8e+04 |
| o_10 | 11 | 4.6 M | 375 / 0 / 0 / 0 | 367 / 367 (0) |  | 27.3 / 33.0 | 1e+07 | 1.2e+05 |
| o_30 | 31 | 13.6 M | 375 / 0 / 0 / 0 | 367 / 367 (0) |  | 31.0 / 42.0 | 2.6e+07 | 2.9e+05 |
| o_100 | 101 | 43.5 M | 375 / 0 / 0 / 0 | 367 / 367 (0) |  | 58.1 / 76.7 | 8.5e+07 | 9.6e+05 |

**member=65536+obj, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| o_own | 8 | 1.1 M | 9 / 0 / 0 / 0 | 9 / 9 (0) |  | 23.7 / 30.2 | 7.2e+05 | 7.6e+03 |
| o_10 | 18 | 5.0 M | 9 / 0 / 0 / 0 | 9 / 9 (0) |  | 25.7 / 32.8 | 4.4e+06 | 4.7e+04 |
| o_30 | 38 | 17.6 M | 9 / 0 / 0 / 0 | 9 / 9 (0) |  | 33.1 / 47.2 | 2.4e+07 | 2.6e+05 |
| o_100 | 108 | 60.8 M | 9 / 0 / 0 / 0 | 9 / 9 (0) |  | 67.8 / 104.7 | 8.6e+07 | 9.5e+05 |

**member=65536+obj+G=8+norule, k13**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| o_own | 1 | 0.5 M | 387 / 0 / 1 / 0 | 350 / 350 (0) |  | 15.8 / 25.1 | 2.1e+06 | 2.8e+04 |
| o_10 | 11 | 4.6 M | 413 / 0 / 0 / 0 | 372 / 372 (0) |  | 18.9 / 26.6 | 1e+07 | 1.2e+05 |
| o_30 | 31 | 13.6 M | 420 / 0 / 0 / 0 | 374 / 374 (0) |  | 25.9 / 33.7 | 2.6e+07 | 2.9e+05 |
| o_100 | 101 | 43.5 M | 397 / 0 / 0 / 0 | 354 / 354 (0) |  | 48.8 / 64.6 | 8.5e+07 | 9.6e+05 |

**member=65536+obj+G=8+norule, n0526**

| step | km | map triples | found / near / wrong / distractor | form 1: place / pose (W) | out-of-map answers | ms median / p90 | map tuples read | candidates |
|---|---|---|---|---|---|---|---|---|
| o_own | 8 | 1.1 M | 393 / 0 / 0 / 0 | 376 / 376 (0) |  | 20.6 / 25.8 | 7.2e+05 | 7.6e+03 |
| o_10 | 18 | 5.0 M | 338 / 0 / 0 / 0 | 328 / 328 (0) |  | 22.4 / 27.6 | 4.4e+06 | 4.7e+04 |
| o_30 | 38 | 17.6 M | 271 / 0 / 0 / 0 | 264 / 264 (0) |  | 29.3 / 41.4 | 2.4e+07 | 2.6e+05 |
| o_100 | 108 | 60.8 M | 159 / 0 / 0 / 0 | 150 / 150 (0) |  | 62.0 / 94.7 | 8.6e+07 | 9.5e+05 |

Reading: with objects only the reads still grow linearly (k13 x41, n0526 x119 from own to 100 km), but the candidates
stay below the cap of 4 M (0.95 M at 100 km), so U with objects only keeps its answers on KITTI (375 at every size). The
vote rule loses answers with the map (NCLT 393 -> 159) because its ratio test meets rivals in the distractor parts.
The corners make the cells of U 20 times fuller on NCLT (1.7 x 10^9 against 8.6 x 10^7 reads at 100 km) and 4.5 times
on KITTI.

## 5. Best design and the target (task 4)

**Design to freeze: U + cell cap K = 4,096 (`engine.extra.cell_cap = 4096`) + member room 65,536
(`member_cap`).** Nothing else changes: the same map, hash radius 0.8 m, query triples, vote, list of 50 groups, count
rule and frozen pair; one value for both data sets. Each probe reads at most 4,096 map triples per lookup cell, spread
evenly over the cell, so the reads per query are bounded by the probes (fixed by the query) and K, not by the map.

Wrong places of the cell caps over all bench runs (own, 10, 30, 100 km on both sets, 300 km on NCLT, out-of-map at
100 km; about 10,000 query runs for K = 4,096 and 8,192; K = 2,048 and 16,384 ran at fewer steps):

| K | wrong place / distractor answer / out-of-map answer | where |
|---|---|---|
| U (no cap) | 0 / 0 / 1 | n0526 x100 |
| 2,048 | 0 / 1 / - | n0526 100 km (count 251, test2 28.25 against theta 27.75) |
| 4,096 | 1 / 0 / 0 | k13 100 km, query 2059 |
| 8,192 | 2 / 0 / 0 | k13 30 km (query 2038), n0526 30 km |
| 16,384 | 0 / 1 / - | n0526 300 km |

The single wrong answers do not fall with K: they come from the decision. On k13 all wrong answers of every lever
(six variants) are queries 2034-2059, a stretch 48-58 m from the map that is answered at the same look-alike about 300 m
away; at the own map U itself scores this look-alike above theta (2064: 45.1 against 41.75) and is saved by the lead
(8 against delta 25). The frozen pair sits 2 above the largest negative of its calibration, so any change of the
votes can move one such query over both thresholds. K = 4,096 has the fewest wrong answers of the caps, the lowest
time, and finds more than U at 100 km on both sets; K = 8,192 finds more at 100 and 300 km (NCLT 701 and 626 against
663 and 569) at twice the reads.

**The target at 100 km** (U = U as configured, the reference of the task; "U, room" = with the member room, same
answers):

| criterion | k13 (KITTI 13), K = 4,096 | n0526 (NCLT), K = 4,096 |
|---|---|---|
| found at 100 km against U at 100 km (at most 2% fewer) | 418 against 407 (+2.7%): **reached** | 663 against 602 (+10.1%): **reached** |
| found against U at its own map | 418 against 441 (-5.2%) | 663 against 796 (-16.7%) |
| form (1) at 100 km, place / pose (W) | 388 / 388 (0) against 385 / 385 (0) | 637 / 637 (0) against 577 / 577 (0) |
| new wrong place / distractor answer | **1 wrong place (query 2059, see above): not reached** | 0: reached |
| out-of-map answers (x100) | 0 (U: 0): reached | 0 (U: 1): reached |
| time per query at 100 km within 2 times U's own-map time | 18.9 ms against 2 x 11.1 ms (U): **reached**; against 2 x 6.8 ms (U with the room): not reached | 22.6 ms against 2 x 68.1 ms (U) and 2 x 25.3 ms (U with the room): **reached** |
| map tuples read, own -> 100 km | 8.1 M -> 74 M (x9 for x79 map triples) | 45 M -> 90 M (x2 for x26) |

**Beyond 100 km (NCLT, 300 km, 353 M map triples):** K = 4,096 reads 98 M map triples per query (90 M at 100 km),
finds 569 against U's 476, no wrong place, no distractor answer; U reads 5.0 x 10^9 and takes 0.94 s per query (exclusive
GPU; the cap 37.5 ms). The reads of the cell cap follow km^0.20 over 8-308 km on NCLT and km^0.51 over 1.2-101 km on KITTI (cells
that pass K still fill up; the reads are bounded by about 32 K per probe). The found answers of the cap fall with the
map as U's do, but slower: NCLT 793 / 778 / 738 / 663 / 569 at 8 / 18 / 38 / 108 / 308 km against U 796 / 770 / 709 /
602 / 476. The loss at 300 km is that of the thinning: in a cell 100 times fuller than K, a true map triple is read
with a probability of K / n.

**Scaling law, plainly.** U: time per query = constant + c x (map triples); the lookup reads a fixed share of the map
per probe (exclusive GPU: U with the room follows km^0.97 on NCLT over 8-308 km and km^0.63 on KITTI over 1-101 km).
U + cell cap: reads per query = sum over the cells hit of min(n, K), bounded by about 32 K per probe; for a map whose
cells are mostly above K the reads stop growing (NCLT: 90 M at 108 km, 98 M at 308 km). The time of K = 4,096 follows
km^0.26 (NCLT, 8-308 km) and km^0.24 (KITTI, 1-101 km); from 100 to 300 km it still doubles (22.6 -> 37.5 ms) at
nearly constant reads, because each read costs more in a larger map (section 6). Bounded reads, not yet constant time.

## 6. Times under the exclusive GPU lock

Exclusive GPU lock (no other GPU job), 400 queries evenly spread over the 1,000, median engine + decision ms per
query (whole call). "U" = U as configured (member tables of 2,048, repeated runs); "U, room" = the member room (same
answers). The bench rows carry the statistics option (one extra kernel, 0.3 ms).

| query set | step (km) | U | U, room | K = 4,096 | K = 8,192 | lookup of K = 4,096 (stage) | map tuples read, K = 4,096 |
|---|---|---|---|---|---|---|---|
| k13 | own (1.2) | 11.1 | 6.8 | 6.5 | 6.8 | 2.3 | 8.0 M |
| k13 | 100 (101) | 303.5 | 112.1 | **18.9** | 29.0 | 11.7 | 74 M |
| n0526 | own (7.5) | 68.1 | 25.3 | 14.2 | 18.5 | 7.8 | 45 M |
| n0526 | 100 (108) | 766.6 | 284.7 | **22.6** | 39.2 | 14.3 | 90 M |
| n0526 | 300 (308) | - | 937.7 | **37.5** | 69.0 | 28.7 | 98 M |

- K = 4,096 at 100 km against U at its own map: k13 18.9 ms = 1.7 times U (11.1 ms; target reached) but 2.8 times U with
  the room (6.8 ms; not reached); n0526 22.6 ms = 0.33 times U (68.1) and 0.89 times U with the room (25.3): reached.
- U's lookup: n0526 16 -> 267 -> 920 ms at 8 / 108 / 308 km (linear in the map). K = 4,096: 7.8 -> 14.3 -> 28.7 ms.
- From 100 to 300 km the reads of K = 4,096 rise by 9% but its lookup time doubles: the lookup recomputes each map
  triple's descriptor from its three map objects (U's storage without descriptors), and these random reads of the map
  objects (9.1 M objects, 220 MB) miss the GPU cache more often in a larger map. A stored descriptor (16 or 20 bytes
  per triple, read in order) would remove this term; not tested here.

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
| `gpu/layout_cache.py`, `gpu/lookup_inplace.py`, `gpu/backend_tri.py` (section 11) | **Change of the lookup structure (layout of the hash table), not of the descriptor or the radius:** `build_layout_sub` writes the entries of every lookup cell sorted by sub-cell (edge r, 32 per cell), the sub-cell starts, the original row of every entry and, optionally, the float32 descriptors in the layout order (form `subf32`); `InplaceGrid.from_cache_sub` loads it; the triple back-end uses it for the lookup options `inplace:sub=1` (fmt `none` or `f32`) when a layout file can be written (before, `sub=1` built the same grid in memory at every load). In the kernel, `ccap` / `cskip` now also act per sub-cell when `sub=1`; new kernel `ip_occ_sub`. | not used unless the lookup option `sub=1` is set; candidates equal to the plain lookup without a cap (unit test `test_sub_layout_file_same_candidates`, and 1,000 of 1,000 answers on the k13 own map) |
| `gpu/layout_cache.py` (`build_layout_quota`, `quota_keep`), `gpu/lookup_inplace.py`, `gpu/backend_tri.py` (section 12) | **Change of the lookup structure:** the sub-cell layout with a fixed quota per sub-cell (lookup options `quota=K`, `qmode=even|first`): only the entries that the kernel reads with `ccap = K` are stored ('even'), or the first K of the stored order ('first'); built in chunks from one engine cache or from the parts of a joint map (no whole table in memory); a thin engine cache (map objects only) for joint maps built from parts; the back-end takes the number of map triples from the layout when the cache holds none. Stored descriptors also in 16 bits (`fmt=f16`, the radius test changes), computed on the GPU in chunks. | not used unless `quota` / `fmt=f16` are set; the quota table gives the answers of the full sub-cell table read with `ccap = K` (unit test with many chunks; 1,000 of 1,000 queries equal on k13 own / 100 km / x100 and n0526 own / 100 km / 300 km / x100; joint map built from the parts equal to the union cache at 100 km) |
| `methods/ours_engine.py` (`n_boreas_views`), `methods/ours_gpu.py` (`_prepare_accept`) (section 13.3) | The number of map views for the chance table is counted from the keyframe counts of the observations instead of building one object list per view: the same number; the load of a 1,000 km map peaks at 8.2 GB host memory instead of a kill at the 10 GB limit. Not an option (no change of any result). |
| `gpu/lookup_inplace.py` (`_store_x16`, `x16_counts`, FMTS x16 / x16c), `gpu/cuda/lookup_inplace.cu` (FMT 5 / 6, `ip_x16_count`), `gpu/backend_tri.py` (section 14) | Option `fmt=x16`: 16-bit fixed-point descriptors in the sub-cell layout with the exact test of the pairs near the radius; the pairs of `f32`. Off by default. |
| `gpu/lookup_inplace.py` (`_store_x8`, FMTS x8 / x8c), `gpu/cuda/lookup_inplace.cu` (FMT 7 / 8: corner of the sub-cell as FMT 3, test of FMT 5), `gpu/backend_tri.py` (section 14.6) | Option `fmt=x8`: 8-bit offsets inside the sub-cell with the exact test of the pairs near the radius; the pairs of `f32`. Off by default. |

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
                                                              # (deleted after the runs: 70 s union, 226 s layout file at the first load)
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

## 10. Test query sets of the map-size study, design D1 (2026-12-07, one run)

**Design D1** (frozen by the lead before this run): U + `cell_cap` 4,096 + `member_cap` 65,536; nothing else changed
(hash radius 0.8 m, the study's maps, list of 50, count rule). No value was changed after a result of these runs; no
step was repeated. The runs carry the statistics option (no change of an answer, 0.3 ms). These are test queries
(KITTI 00, MulRan DCC02, NCLT 2012-02-04): no variant and no lever was run on them.

- **Queries and maps:** the study's 1,000 queries per set (`mapsize.queries`) and the plans `kitti00/all`,
  `dcc02/all`, `nclt0204/all`: own map, 10, 30, 100 km and the out-of-map steps x10, x30, x100 (the study's joint maps
  and engine caches, read only). The query landmarks were computed by the method's extractor (the same values; the
  study's query landmarks were not in the shared landmark cache). Bench query sets `t_kitti00`, `t_dcc02`,
  `t_nclt0204` ([bench.py](../scripts/scale_lookup/bench.py)); job script
  [test_d1.sh](../scripts/scale_lookup/test_d1.sh); evaluation [test_eval.py](../scripts/scale_lookup/test_eval.py).
- **300 km not run:** the plan's 300 km step needs parts that were never built: the Boreas part 2025-07-18 (19,390
  keyframes, 39 km) in all three plans, and Boreas 2025-08-13 and KITTI 11 in some. The study's build of these parts died
  at the 10 GB rule (the landmark-map builder holds all observations of a part in memory); building them is outside the
  memory rule and the time left.
- **Decisions on the same runs:** (a) the frozen pair of U for the data set (KITTI 41.75 / 25, MulRan across sessions
  43.125 / 40, NCLT 27.75 / 2), as in the study. (b) **Rule A** of docs/map_null.md section 10 (branch `map-null`
  merged at 4f4af72): the frozen tail model and level 1e-3 on the count and on the lead, with the statistics of the
  OWN map computed with D1 (map-only step, all views, 30 m exclusion; `bench.py nullstat`, reusing
  `map_null.run_views`): KITTI 00 map 944 views (14 s), DCC01 map 2,044 views (33 s), NCLT 2012-01-15 map the existing
  D1 file of section 10 (3,549 views). Levels (theta / delta in counts): KITTI 00 84.7 / 22.8, DCC01 51.8 / 29.6, NCLT
  28.9 / 16.7. Never refitted on a joint map. **The form of rule A was chosen after a first look at these query sets
  with U as it was (map_null.md section 8) and then confirmed on the development joint maps (section 10); D1 and
  rule A were fixed before this run.**
- **Times:** exclusive GPU lock, 400 queries evenly spread, median / p90 of the whole call (engine + decision), in-map
  steps; out-of-map steps: the shared-lock run of all 1,000 queries. U (study) and BEVPlace++ (study): found and median ms
  copied by code from the study's stored result files (`mapsize/runs/<set>_all/<step>/`) with the study's own
  decisions (its runs ran under the exclusive lock); the stored baseline rows are unchanged.
- Found = 2 m and 5 deg; wrong = beyond 15 m inside the own-map box; distractor = an answer in a distractor part; form 1
  = the positives (an own-map frame within 5 m): right by place (5 m) / by pose (W = answers on positives beyond 5 m).
  Output: `data/work/demos/scale_lookup/test_rerun.json` (one record per set, step and rule).

| query set | step | km | map triples | rule | found / near / wrong / distractor | form 1: place / pose (W) of positives | out-of-map | ms median / p90 | map tuples read | U (study): found, ms | BEVPlace++ (study): found, ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kitti00 | own | 2 | 1.7 M | pair | 578 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 9.1 / 12.3 | 1.9e+07 | 575, 29.3 | 510, 17.2 |
| kitti00 | own | 2 | 1.7 M | ruleA | 560 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 9.1 / 12.3 | 1.9e+07 | 575, 29.3 | 510, 17.2 |
| kitti00 | 10 | 12 | 9.2 M | pair | 566 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 15.0 / 19.0 | 4.9e+07 | 570, 96.7 | 510, 17.1 |
| kitti00 | 10 | 12 | 9.2 M | ruleA | 557 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 15.0 / 19.0 | 4.9e+07 | 570, 96.7 | 510, 17.1 |
| kitti00 | 30 | 32 | 26.3 M | pair | 562 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 18.2 / 21.2 | 6.6e+07 | 560, 210.3 | 510, 17.6 |
| kitti00 | 30 | 32 | 26.3 M | ruleA | 553 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 18.2 / 21.2 | 6.6e+07 | 560, 210.3 | 510, 17.6 |
| kitti00 | 100 | 102 | 85.9 M | pair | 558 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 21.7 / 24.4 | 8.5e+07 | 539, 505.2 | 510, 18.3 |
| kitti00 | 100 | 102 | 85.9 M | ruleA | 549 / 0 / 0 / 0 | 507 / 507 (0) of 507 |  | 21.7 / 24.4 | 8.5e+07 | 539, 505.2 | 510, 18.3 |
| kitti00 | x10 | 10 | 7.5 M | pair |  |  | 0 | 14.6 / 18.6 | 4.5e+07 | 0 answers, 68.8 | 0 answers, 17.3 |
| kitti00 | x10 | 10 | 7.5 M | ruleA |  |  | 0 | 14.6 / 18.6 | 4.5e+07 | 0 answers, 68.8 | 0 answers, 17.3 |
| kitti00 | x30 | 30 | 24.6 M | pair |  |  | 0 | 19.0 / 24.3 | 6.4e+07 | 0 answers, 187.8 | 0 answers, 17.3 |
| kitti00 | x30 | 30 | 24.6 M | ruleA |  |  | 0 | 19.0 / 24.3 | 6.4e+07 | 0 answers, 187.8 | 0 answers, 17.3 |
| kitti00 | x100 | 100 | 84.2 M | pair |  |  | 0 | 23.4 / 38.8 | 8.5e+07 | 0 answers, 486.8 | 0 answers, 18.2 |
| kitti00 | x100 | 100 | 84.2 M | ruleA |  |  | 0 | 23.4 / 38.8 | 8.5e+07 | 0 answers, 486.8 | 0 answers, 18.2 |
| dcc02 | own | 5 | 4.7 M | pair | 215 / 668 / 0 / 0 | 624 / 214 (118) of 790 |  | 8.2 / 12.1 | 1.7e+07 | 211, 12.2 | 202, 13.4 |
| dcc02 | own | 5 | 4.7 M | ruleA | 214 / 665 / 0 / 0 | 628 / 213 (116) of 790 |  | 8.2 / 12.1 | 1.7e+07 | 211, 12.2 | 202, 13.4 |
| dcc02 | 10 | 15 | 11.4 M | pair | 215 / 667 / 0 / 0 | 630 / 215 (115) of 790 |  | 10.7 / 15.1 | 3.1e+07 | 209, 39.6 | 202, 13.5 |
| dcc02 | 10 | 15 | 11.4 M | ruleA | 213 / 664 / 0 / 0 | 627 / 213 (113) of 790 |  | 10.7 / 15.1 | 3.1e+07 | 209, 39.6 | 202, 13.5 |
| dcc02 | 30 | 35 | 27.6 M | pair | 214 / 658 / 0 / 0 | 623 / 214 (117) of 790 |  | 13.4 / 17.7 | 4.5e+07 | 208, 102.6 | 202, 13.6 |
| dcc02 | 30 | 35 | 27.6 M | ruleA | 211 / 651 / 0 / 0 | 618 / 211 (115) of 790 |  | 13.4 / 17.7 | 4.5e+07 | 208, 102.6 | 202, 13.6 |
| dcc02 | 100 | 105 | 81.3 M | pair | 213 / 636 / 0 / 0 | 612 / 213 (114) of 790 |  | 16.9 / 20.6 | 6.4e+07 | 199, 282.6 | 202, 14.1 |
| dcc02 | 100 | 105 | 81.3 M | ruleA | 209 / 633 / 0 / 0 | 608 / 209 (111) of 790 |  | 16.9 / 20.6 | 6.4e+07 | 199, 282.6 | 202, 14.1 |
| dcc02 | x10 | 10 | 6.7 M | pair |  |  | 0 | 9.8 / 29.8 | 2.3e+07 | 0 answers, 20.1 | 0 answers, 13.4 |
| dcc02 | x10 | 10 | 6.7 M | ruleA |  |  | 0 | 9.8 / 29.8 | 2.3e+07 | 0 answers, 20.1 | 0 answers, 13.4 |
| dcc02 | x30 | 30 | 22.9 M | pair |  |  | 0 | 12.6 / 16.8 | 4.1e+07 | 0 answers, 75.6 | 0 answers, 13.5 |
| dcc02 | x30 | 30 | 22.9 M | ruleA |  |  | 0 | 12.6 / 16.8 | 4.1e+07 | 0 answers, 75.6 | 0 answers, 13.5 |
| dcc02 | x100 | 100 | 76.6 M | pair |  |  | 0 | 17.9 / 40.2 | 6.3e+07 | 0 answers, 250.9 | 0 answers, 14.0 |
| dcc02 | x100 | 100 | 76.6 M | ruleA |  |  | 0 | 17.9 / 40.2 | 6.3e+07 | 0 answers, 250.9 | 0 answers, 14.0 |
| nclt0204 | own | 8 | 4.6 M | pair | 883 / 1 / 0 / 0 | 827 / 826 (0) of 927 |  | 13.2 / 20.3 | 4.1e+07 | 875, 60.5 | 824, 14.0 |
| nclt0204 | own | 8 | 4.6 M | ruleA | 865 / 1 / 0 / 0 | 810 / 809 (0) of 927 |  | 13.2 / 20.3 | 4.1e+07 | 875, 60.5 | 824, 14.0 |
| nclt0204 | 10 | 18 | 13.8 M | pair | 874 / 1 / 0 / 0 | 820 / 819 (0) of 927 |  | 17.3 / 24.3 | 6.2e+07 | 857, 153.9 | 824, 13.7 |
| nclt0204 | 10 | 18 | 13.8 M | ruleA | 860 / 1 / 0 / 0 | 808 / 807 (0) of 927 |  | 17.3 / 24.3 | 6.2e+07 | 857, 153.9 | 824, 13.7 |
| nclt0204 | 30 | 38 | 36.6 M | pair | 863 / 1 / 1 / 0 | 810 / 809 (1) of 927 |  | 19.2 / 24.1 | 7.4e+07 | 824, 274.5 | 824, 13.9 |
| nclt0204 | 30 | 38 | 36.6 M | ruleA | 849 / 1 / 0 / 0 | 798 / 797 (0) of 927 |  | 19.2 / 24.1 | 7.4e+07 | 824, 274.5 | 824, 13.9 |
| nclt0204 | 100 | 108 | 120.8 M | pair | 817 / 2 / 0 / 0 | 770 / 768 (0) of 927 |  | 22.1 / 26.3 | 8.8e+07 | 736, 709.8 | 824, 14.9 |
| nclt0204 | 100 | 108 | 120.8 M | ruleA | 803 / 1 / 0 / 0 | 756 / 755 (0) of 927 |  | 22.1 / 26.3 | 8.8e+07 | 736, 709.8 | 824, 14.9 |
| nclt0204 | x10 | 10 | 9.3 M | pair |  |  | 0 | 15.1 / 22.1 | 5.2e+07 | 1 answers, 92.4 | 0 answers, 13.6 |
| nclt0204 | x10 | 10 | 9.3 M | ruleA |  |  | 0 | 15.1 / 22.1 | 5.2e+07 | 1 answers, 92.4 | 0 answers, 13.6 |
| nclt0204 | x30 | 30 | 32.0 M | pair |  |  | 2 | 18.7 / 24.1 | 7.3e+07 | 0 answers, 228.3 | 0 answers, 13.8 |
| nclt0204 | x30 | 30 | 32.0 M | ruleA |  |  | 1 | 18.7 / 24.1 | 7.3e+07 | 0 answers, 228.3 | 0 answers, 13.8 |
| nclt0204 | x100 | 100 | 116.3 M | pair |  |  | 1 | 21.8 / 25.8 | 8.7e+07 | 1 answers, 632.9 | 0 answers, 14.5 |
| nclt0204 | x100 | 100 | 116.3 M | ruleA |  |  | 0 | 21.8 / 25.8 | 8.7e+07 | 1 answers, 632.9 | 0 answers, 14.5 |

Reading:

- **Found:** D1 with the pair finds at least as much as U at every in-map step and more at 100 km: KITTI 00 558 against
  539, DCC02 213 (+636 near) against 199 (+633), NCLT 817 against 736. BEVPlace++ at 100 km: 510, 202, 824. Rule A
  costs 9 (KITTI 00), 4 (DCC02) and 14 (NCLT) answers against the pair at 100 km.
- **Time at 100 km:** D1 21.7 / 16.9 / 22.1 ms (exclusive) against U's stored 505 / 283 / 710 ms; BEVPlace++ 18.3 /
  14.1 / 14.9 ms. D1 at 100 km against U at its own map (29.3 / 12.2 / 60.5 ms): 0.74 / 1.39 / 0.37 times. From the own
  map to 100 km the time of D1 grows 9.1 -> 21.7, 8.2 -> 16.9, 13.2 -> 22.1 ms.
- **False answers, pair:** NCLT 1 wrong place at 30 km, out-of-map answers 2 (x30) and 1 (x100); KITTI 00 and DCC02
  none. (U in the study, pair: NCLT 1 wrong at 10 km, 1 distractor answer at 100 km, out-of-map 1 at x10 and 1 at x100.)
- **False answers, rule A:** no wrong place and no distractor answer on any set and step; one out-of-map answer on NCLT
  at x30 (a look-alike in a distractor part with count 36.5 and lead 26.4: -log10 p = 4.1 and 4.6, above the level 3
  on both). The two other out-of-map answers of the pair (counts 28.0 and 28.25, leads 6.8 and 4.3) are refused.

## 11. Sub-cell order of the lookup cells (development; lead's task of 2026-12-07)

**Change of the lookup structure** (the layout of the hash table; the descriptor, the radius and the map triples are
unchanged; option off by default: lookup `inplace:fmt=none,sub=1` or `inplace:fmt=f32,sub=1`; record in section 8).

- **Layout.** At the map build (`layout_cache.build_layout_sub`, the layout file next to the engine cache), the entries
  of every lookup cell (edge 2 r = 1.6 m) are sorted by their sub-cell (edge r: one bit per dimension, 2^5 = 32
  sub-cells per cell), then by map row. The file holds the sub-cell starts (4 bytes per sub-cell), the original row of
  every entry (4 bytes per triple: the reference order inside the bucket that straddles the candidate cap) and,
  with `fmt=f32`, the 5 descriptor values in float32 in the layout order (20 bytes per triple). GPU memory per map
  triple: plain 12 bytes; sub-cell order 16 bytes; with stored descriptors 36 bytes (n0526 100 km: 1.45 -> 1.93 ->
  4.35 GB for 120.8 M triples, plus 4 bytes x 32 per cell).
- **Lookup.** A probe visits the 32 cells as before but reads only the sub-cells whose box lies within the radius (plus
  1 mm): per dimension at most 3 of the 4 sub-cells of the two cells. The kernel existed (`sub=1`, built in memory at
  every load); it is now loaded from the layout file. With `fmt=f32` the radius test reads the descriptor in order
  instead of fetching the three map landmarks.
- **Exactness.** Without a cap the candidates are those of the plain lookup: unit test (synthetic map, with and without
  stored descriptors, cap off and cap inside the candidates: the same (slot, original row) set and the same result), and
  on real maps 1,000 of 1,000 queries give the same answer and scores (k13 own map and 100 km, plain against sub-cell
  order; k13 own and 100 km, recomputed against stored descriptors, for every cap).
- **Cap rule.** `cell_cap` K_s acts per sub-cell: a sub-cell with more than K_s entries is read at K_s entries spread
  evenly over it. A probe touches about 3^5 / 4^5 of the volume it read before; over the 32 cells of a probe that is
  about 8 sub-cells per cell, so K_s = 512 bounds the reads per cell as D1's K = 4,096 does (8 x 512). K_s = 256 is the
  half budget, 1,024 and 2,048 the double and fourfold.

Results (the own-map, 100 km and x100 rows of the stored descriptors ran with a first form that read float32 copies of the engine cache's descriptors; the 300 km rows and all timing rows with the descriptors computed on the GPU; both gave the answers of the recomputed form; shared GPU for the times of this table; found / near / wrong / distractor with the frozen pair; oracle: true
place is the first group, among the positives; reads = map triples read per query, median):

**k13** (cells: found / near / wrong / distractor; reads; candidates; oracle true place first)

| variant | own | 100 | x100 |
|---|---|---|---|
| U, room (no cap) | 441 / 0 / 0 / 0; 8 M; 0.19 M; 388 | 407 / 0 / 0 / 0; 385 M; 7.03 M; 386 | 0 |
| U, sub-cell order (no cap) | 441 / 0 / 0 / 0; 2 M; 0.19 M; 388 | 407 / 0 / 0 / 0; 93 M; 7.03 M; 386 | - |
| D1: K = 4,096 per cell | 443 / 0 / 0 / 0; 8 M; 0.18 M; 389 | 418 / 0 / 1 / 0; 74 M; 0.97 M; 388 | 0 |
| K = 8,192 per cell | 441 / 0 / 0 / 0; 8 M; 0.19 M; 388 | 419 / 0 / 0 / 0; 119 M; 1.64 M; 388 | 0 |
| K = 16,384 per cell | - | - | - |
| sub-cells, K_s = 256, stored descriptors | 444 / 0 / 0 / 0; 2 M; 0.16 M; 389 | 420 / 0 / 2 / 0; 22 M; 1.24 M; 388 | 0 |
| sub-cells, K_s = 512, stored descriptors | 442 / 0 / 0 / 0; 2 M; 0.18 M; 389 | 417 / 0 / 0 / 0; 34 M; 1.98 M; 388 | 0 |
| sub-cells, K_s = 1,024, stored descriptors | 441 / 0 / 0 / 0; 2 M; 0.19 M; 388 | 419 / 0 / 0 / 0; 48 M; 2.98 M; 388 | 0 |
| sub-cells, K_s = 2,048, stored descriptors | 441 / 0 / 0 / 0; 2 M; 0.19 M; 388 | 417 / 0 / 0 / 0; 63 M; 4.13 M; 387 | - |

**n0526** (cells: found / near / wrong / distractor; reads; candidates; oracle true place first)

| variant | own | 100 | m300 | x100 |
|---|---|---|---|---|
| U, room (no cap) | 796 / 0 / 0 / 0; 73 M; 1.65 M; 857 | 602 / 0 / 0 / 0; 1702 M; 37.00 M; 666 | 476 / 0 / 0 / 0; 4960 M; 107.69 M; 549 | 1 |
| U, sub-cell order (no cap) | 796 / 0 / 0 / 0; 18 M; 1.65 M; 857 | 602 / 0 / 0 / 0; 418 M; 37.00 M; 666 | - | - |
| D1: K = 4,096 per cell | 793 / 2 / 0 / 0; 45 M; 0.86 M; 858 | 663 / 0 / 0 / 0; 90 M; 1.36 M; 749 | 569 / 0 / 0 / 0; 98 M; 1.46 M; 658 | 0 |
| K = 8,192 per cell | 791 / 0 / 0 / 0; 59 M; 1.21 M; 862 | 701 / 2 / 0 / 0; 165 M; 2.55 M; 769 | 626 / 0 / 0 / 0; 186 M; 2.79 M; 704 | 0 |
| K = 16,384 per cell | - | - | 642 / 0 / 0 / 1; 347 M; 5.27 M; 705 | - |
| sub-cells, K_s = 256, stored descriptors | 790 / 2 / 0 / 0; 11 M; 0.80 M; 857 | 701 / 0 / 0 / 0; 28 M; 1.75 M; 768 | 621 / 0 / 0 / 0; 32 M; 1.91 M; 698 | 0 |
| sub-cells, K_s = 512, stored descriptors | 795 / 1 / 0 / 0; 14 M; 1.09 M; 860 | 714 / 1 / 0 / 0; 51 M; 3.20 M; 784 | 658 / 1 / 0 / 1; 59 M; 3.62 M; 729 | 1 |
| sub-cells, K_s = 1,024, stored descriptors | 794 / 1 / 0 / 0; 16 M; 1.34 M; 862 | 714 / 1 / 0 / 0; 89 M; 5.67 M; 781 | - | 0 |
| sub-cells, K_s = 2,048, stored descriptors | 797 / 1 / 0 / 0; 18 M; 1.56 M; 860 | 683 / 1 / 0 / 0; 146 M; 9.59 M; 749 | - | - |

Times under the exclusive GPU lock (400 queries evenly spread; median / p90 ms of the whole call; the sub-cell rows
with the stored descriptors computed on the GPU at the load):

| variant | k13 own | k13 100 km | n0526 own | n0526 100 km | n0526 300 km |
|---|---|---|---|---|---|
| U, room (no cap) | 6.8 / 9.8 | 112.1 / 188.9 | 25.3 / 40.6 | 284.7 / 432.0 | 937.7 / 1510.8 |
| D1: K = 4,096 per cell | 6.5 / 9.0 | 18.9 / 21.7 | 14.2 / 19.5 | 22.6 / 25.9 | 37.5 / 42.1 |
| K = 8,192 per cell | 6.8 / 9.6 | 29.0 / 36.2 | 18.5 / 28.1 | 39.2 / 46.3 | 69.0 / 79.7 |
| sub-cells + stored descriptors, no cap (U's answers) | 4.9 / 6.1 | 24.2 / 28.0 | - | - | - |
| sub-cells + stored descriptors, K_s = 256 | 4.8 / 5.5 | **9.4 / 11.0** | 6.9 / 8.6 | **12.8 / 15.1** | **15.3 / 18.0** |
| sub-cells + stored descriptors, K_s = 512 | 4.8 / 5.7 | 12.3 / 15.8 | 8.0 / 10.9 | 19.3 / 23.8 | 24.3 / 27.7 |
| sub-cells + stored descriptors, K_s = 1,024 | 4.9 / 6.0 | 16.0 / 21.0 | 9.0 / 13.2 | 23.1 / 25.2 | 27.3 / 30.3 |

Reading:

- **Reads without a cap fall 3.8-4.1 times at the same answers** (k13 100 km 385 -> 93 M, n0526 100 km 1,702 -> 418 M;
  U's answers unchanged). With the stored descriptors U itself (no cap) takes 24.2 ms on k13 at 100 km against 112.1
  ms.
- **D1's answers at a third of the reads (K_s = 256):** n0526 701 found at 100 km (D1 663) with 28 M reads (D1 90 M),
  12.8 ms (D1 22.6); at 300 km 621 (D1 569, K = 8,192 626) with 32 M reads (D1 98 M), 15.3 ms (D1 37.5). k13 at 100
  km 420 (D1 418) with 22 M reads (D1 74 M), 9.4 ms (D1 18.9). Oracle "true place first": n0526 768 / 698 against D1
  749 / 658 at 100 / 300 km.
- **The answers of a 4 times larger cap at about D1's reads (K_s = 512):** n0526 714 at 100 km (K = 8,192: 701) and 658
  at 300 km (K = 16,384: 642) with 51 M and 59 M reads (D1 90 M and 98 M), 19.3 and 24.3 ms (D1 22.6 and 37.5).
- **Larger K_s hit U's candidate cap:** the reads inside the ball give more candidates per read (n0526 100 km: 3.2 M at
  K_s = 512, 5.7 M at 1,024, 9.6 M at 2,048), so above K_s = 512 the 4 M cap of U drops candidates again (K_s = 2,048:
  683 found).
- **Per-read cost:** from 100 to 300 km the time of K_s = 256 rises 12.8 -> 15.3 ms (+20%) at 28 -> 32 M reads; D1
  rises 22.6 -> 37.5 ms (+66%) at 90 -> 98 M reads. The stored descriptors remove most of the growth of the cost per
  read (the gather of three map landmarks).
- **False answers (frozen pair):** K_s = 256: k13 100 km 2 wrong places (queries 2064 and 2066, the look-alike stretch
  48-58 m from the map of section 5; test2 42.6 and 46.9 against theta 41.75), n0526 none, x100 0 on both. K_s = 512:
  k13 none; n0526 1 distractor answer at 300 km (count 28.25 against theta 27.75) and 1 out-of-map answer at x100 (the
  same query as U's own out-of-map answer, count 28.25). These sit at the margin of the frozen pair as before; the NCLT
  ones lie below the rule-A level of the own map (28.9, section 10), the k13 ones do not depend on the lookup structure.
- **Memory and build:** GPU 16 bytes per map triple with the sub-cell order (U: 12), 36 with the stored descriptors
  (n0526 300 km: 4.2 GB -> 12.7 GB resident; within the GPU but no longer small). Layout build of the 300 km map with
  sub-cells: 130 s, host peak about 11 GB (the sort of 353 M combined keys on the host; at the 12 GB rule). A stored
  float32 descriptor written into the layout file needed a random gather of the float64 descriptors of the engine cache
  (14 GB) and was too slow at 300 km (stopped after 19 minutes); the descriptors are computed on the GPU at the load
  instead (the operations of the radius test without stored descriptors, so the same values; unit test and 2,000 of
  2,000 answers equal on k13).

**Proposal (not frozen; the lead decides): D2 = U + sub-cell order + stored descriptors + K_s = 256 per sub-cell +
member room.** Against D1 on development data: more answers at every step on NCLT (100 km +38, 300 km +52), equal on
KITTI 13, a third of the reads and 0.4-0.6 times the time (exclusive lock); the cost is GPU memory (36 instead of 12
bytes per map triple) and the 2 single wrong places of the KITTI 13 look-alike stretch at 100 km (a decision issue
shared by every variant that changes the votes there). K_s = 512 is the alternative with the most answers.

### 11.1 Rule A on D1 and the sub-cell designs (lead's closing task, 2026-12-07)

Rule A (docs/map_null.md section 10): the frozen tail model, level 1e-3 on the count and on the lead, statistics of the
OWN map computed with the design itself (map-only step, all views, 30 m exclusion), never refitted on a joint map;
beside it the frozen pair of U. `bench.py nullstat --design D1 | sub256 | sub512` computes the statistics
(`sub_ruleA.sh`); `sub_rule.py` applies both rules to the stored runs. Cells: found / near / wrong / distractor;
x100: out-of-map answers. Exclusive times (400 queries) where they were measured; GPU memory of the map as loaded
(resident, GB; the sub-cell rows hold the stored descriptors: 36 bytes per map triple against 12).

| set | design | rule | own | 10 km | 30 km | 100 km | 300 km | x100 |
|---|---|---|---|---|---|---|---|---|
| k13 | D1 (K 4,096 per cell) | frozen pair | 443/0/0/0 | 429/0/0/0 | 428/0/0/0 | 418/0/1/0 | - | 0 out-of-map |
| k13 | D1 (K 4,096 per cell) | rule A | 443/0/0/0 | 426/0/0/0 | 427/0/0/0 | 416/0/0/0 | - | 0 out-of-map |
| k13 | D1 (K 4,096 per cell) | exclusive ms median / p90 | 6.5 / 9.0 | - | - | 18.9 / 21.7 | - | - |
| k13 | D1 (K 4,096 per cell) | GPU map GB (resident) | 0.02 | 0.36 | 0.34 | 1.12 | - | 1.11 |
| k13 | sub-cells K_s 256 | frozen pair | 444/0/0/0 | 432/0/0/0 | 428/0/1/0 | 420/0/2/0 | - | 0 out-of-map |
| k13 | sub-cells K_s 256 | rule A | 444/0/0/0 | 429/0/0/0 | 425/0/0/0 | 418/0/0/0 | - | 0 out-of-map |
| k13 | sub-cells K_s 256 | exclusive ms median / p90 | 4.8 / 5.5 | - | - | 9.4 / 11.0 | - | - |
| k13 | sub-cells K_s 256 | GPU map GB (resident) | 0.05 | 0.58 | 0.98 | 3.20 | - | 3.16 |
| k13 | sub-cells K_s 512 | frozen pair | 442/0/0/0 | 428/0/0/0 | 426/0/0/0 | 417/0/0/0 | - | 0 out-of-map |
| k13 | sub-cells K_s 512 | rule A | 442/0/0/0 | 426/0/0/0 | 426/0/0/0 | 415/0/0/0 | - | 0 out-of-map |
| k13 | sub-cells K_s 512 | exclusive ms median / p90 | 4.8 / 5.7 | - | - | 12.3 / 15.8 | - | - |
| k13 | sub-cells K_s 512 | GPU map GB (resident) | 0.05 | 0.58 | 0.98 | 3.20 | - | 3.16 |
| n0526 | D1 (K 4,096 per cell) | frozen pair | 793/2/0/0 | 778/2/0/0 | 738/2/0/0 | 663/0/0/0 | 569/0/0/0 | 0 out-of-map |
| n0526 | D1 (K 4,096 per cell) | rule A | 762/0/0/0 | 749/1/0/0 | 712/2/0/0 | 639/0/0/0 | 549/0/0/0 | 0 out-of-map |
| n0526 | D1 (K 4,096 per cell) | exclusive ms median / p90 | 14.2 / 19.5 | - | - | 22.6 / 25.9 | 37.5 / 42.1 | - |
| n0526 | D1 (K 4,096 per cell) | GPU map GB (resident) | 0.06 | 0.83 | 0.48 | 1.58 | 4.60 | 1.52 |
| n0526 | sub-cells K_s 256 | frozen pair | 790/2/0/0 | 770/1/0/0 | 740/0/0/0 | 701/0/0/0 | 621/0/0/0 | 0 out-of-map |
| n0526 | sub-cells K_s 256 | rule A | 778/0/0/0 | 758/0/0/0 | 736/0/0/0 | 691/0/0/0 | 616/0/0/0 | 0 out-of-map |
| n0526 | sub-cells K_s 256 | exclusive ms median / p90 | 6.9 / 8.6 | - | - | 12.8 / 15.1 | 15.3 / 18.0 | - |
| n0526 | sub-cells K_s 256 | GPU map GB (resident) | 0.18 | 1.18 | 1.39 | 4.52 | 13.14 | 4.35 |
| n0526 | sub-cells K_s 512 | frozen pair | 795/1/0/0 | 788/1/0/0 | 760/2/0/0 | 714/1/0/0 | 658/1/0/1 | 1 out-of-map |
| n0526 | sub-cells K_s 512 | rule A | 778/1/0/0 | 763/0/0/0 | 735/0/0/0 | 704/0/0/0 | 642/1/0/0 | 0 out-of-map |
| n0526 | sub-cells K_s 512 | exclusive ms median / p90 | 8.0 / 10.9 | - | - | 19.3 / 23.8 | 24.3 / 27.7 | - |
| n0526 | sub-cells K_s 512 | GPU map GB (resident) | 0.18 | 1.18 | 1.39 | 4.52 | 13.14 | 4.35 |

Statistics and levels (theta / delta in counts):

- k13, D1 (K 4,096 per cell): theta / delta 55.35 / 33.25 (509 views) [statistics: own]
- k13, sub-cells K_s 256: theta / delta 53.94 / 28.97 (509 views) [statistics: own]; descriptor agent: 53.94 / 28.97 (509 views)
- k13, sub-cells K_s 512: theta / delta 53.02 / 32.27 (509 views) [statistics: own]; descriptor agent: 53.02 / 32.27 (509 views)
- n0526, D1 (K 4,096 per cell): theta / delta 28.93 / 16.75 (3549 views) [statistics: own]
- n0526, sub-cells K_s 256: theta / delta 27.03 / 16.11 (3549 views) [statistics: own]; descriptor agent: 27.03 / 16.11 (3549 views)
- n0526, sub-cells K_s 512: theta / delta 27.90 / 16.21 (3549 views) [statistics: own]; descriptor agent: 27.90 / 16.21 (3549 views)

Status and reading:

- **Statistics.** The own-map statistics of this branch (`nullstat --design sub256 | sub512`, finished after the hand-back
  of 2026-12-07) give the same levels as the descriptor agent's files of the same designs, to the last digit (table
  above). The table uses this branch's files; the 10 and 30 km steps of the sub-cell designs are included.
- **Sub-cell K_s = 256 + rule A has zero false answers on every development run:** no wrong place, no distractor answer
  and no out-of-map answer on k13 (own, 10, 30, 100 km, x100) and n0526 (own, 10, 30, 100, 300 km, x100). Under the
  frozen pair the same runs have 3 wrong places on k13 (1 at 30 km, 2 at 100 km).
- **Found with rule A, own map -> 100 km -> 300 km:** sub-cell K_s 256: k13 444 -> 418 (-5.9%); n0526 778 -> 691
  (-11.2%) -> 616 (-20.8%). D1: k13 443 -> 416 (-6.1%); n0526 762 -> 639 (-16.1%) -> 549 (-28.0%). Sub-cell K_s 512:
  k13 442 -> 415; n0526 778 -> 704 -> 642, with one near answer and no false answer under rule A (its pair answers at
  count 28.25, one distractor and one out-of-map, are refused).
- **Rule A against the pair:** rule A costs 0.5% of the found answers at 100 km on k13 and 1.4% on n0526 (300 km: 0.8% and 2.4% for K_s 256 and 512) and
  refuses every false answer of the pair in these runs.
- **GPU memory of the map:** sub-cell rows 3.2 GB (k13 100 km), 4.5 GB (n0526 100 km), 13.1 GB (n0526 300 km), against
  1.1, 1.6 and 4.6 GB for D1 (stored descriptors: 36 against 12 bytes per map triple).


## 12. Fixed quota table, build in chunks, lower-memory forms, table on disk (2026-12-08; development query sets)

Branch `work/scale` (from `devel`). First check: on `devel` the sub-cell design with 256 per sub-cell gives the stored
answers and counts of section 11 (k13 and n0526 own maps: 1,000 of 1,000 queries equal in every answer, score and
count).

### 12.1 Fixed quota table (task 1)

The bounded read takes the same entries of a sub-cell for every query: with `ccap = 256` the kernel reads the entries
floor(i n / 256), i < 256, of a sub-cell with n > 256 entries. The quota table stores only these entries
(`layout_cache.build_layout_quota`, lookup option `quota=256`); the lookup then reads every stored entry. The option
`qmode=first` keeps the first 256 entries of the stored order instead (for an order by landmark stability; not run
here). Result: the same candidates and answers as the present form at every step (table of 12.3: identical rows; the
comparison of every answer, score, vote and count gave 0 differences on k13 own / 100 km / x100 and n0526 own / 100
km / 300 km / x100). The quota table keeps 91% (k13 own), 79% (n0526 own), 40% / 38% (100 km) and 28% (300 km) of the
map triples.

Both forms with float32 descriptors stored on the GPU (20 bytes per entry), so that only the table changes. "GPU" is
the GPU memory of the loaded map (table, map objects, object grid). Load = the stored table from the file to the GPU
(quota table without stored descriptors; the f32 form computes its descriptors at load, +4 to +11 s).

| query set | step (km) | map triples | quota table: entries kept | GPU present form | GPU quota table | GPU bytes per km (quota) | load s (quota) | answers |
|---|---|---|---|---|---|---|---|---|
| k13 | own (1.2) | 1.08 M | 1.0 M (91%) | 0.05 GB | 0.04 GB | 35 MB | 0.2 | equal |
| k13 | 100 (101) | 85.3 M | 34.5 M (40%) | 3.20 GB | 1.37 GB | 13.6 MB | 3.5 | equal |
| k13 | x100 (100) | 84.2 M | 34.2 M (41%) | 3.16 GB | 1.36 GB | 13.6 MB | 2.8 | equal |
| n0526 | own (7.5) | 4.56 M | 3.6 M (79%) | 0.18 GB | 0.15 GB | 20 MB | 0.9 | equal |
| n0526 | 100 (108) | 120.8 M | 46.1 M (38%) | 4.52 GB | 1.83 GB | 17.0 MB | 7.6 | equal |
| n0526 | 300 (308) | 353.3 M | 97.3 M (28%) | 13.14 GB | 3.92 GB | 12.7 MB | 12.3 | equal |
| n0526 | x100 (100) | 116.3 M | 45.1 M (39%) | 4.35 GB | 1.79 GB | 17.9 MB | 6.9 | equal |

"equal": every answer, score, vote and count of every query of the set is the same (out-of-map steps: the same 0
answers). The entries kept fall with map size (91% to 28%): a large map has more full sub-cells, and
the quota cuts each of them to 256. Unit test: `tests/test_gpu_scale.py::test_quota_layout_same_candidates` (quota 2
and 5, chunks of 1,000 triples, the same candidates as the full table with the read cap).

### 12.2 Table build in chunks (task 2)

`build_layout_quota` builds the table from a list of blocks (an engine cache, or the parts of a joint map with their
object offsets and mirror flags) in four passes over chunks of 4 M triples: (1) minimum and maximum of the float32
descriptors (the grid origin and key width), (2) entries per sub-cell, (3) the kept entries of each chunk (place in the
sub-cell = entries of earlier chunks + rank in the chunk, so the selection is that of the whole table) to a temporary
file, (4) the kept entries sorted by (sub-cell, map row) in buckets of about 16 M entries and written. The full table
never exists: host memory is one chunk, the counts of the sub-cells (16 bytes per occupied sub-cell) and one bucket. A
joint map is built from the parts directly (`bench.py joint`): the joint landmark map, a thin engine cache (map objects
only, no union cache of the triples) and the quota table. Check: the 100 km map built from its 24 parts gives 1,000 of
1,000 answers equal to the map built from the union cache.

Build of the quota table (256 per sub-cell) for maps of n0526, measured. The 1,000 km map is a build and memory test
only: the own map, the 100 km plan parts and mirrored copies of them to 1,000 km (step `jm1000`; 231 blocks, 207
mirrored). Copies of the same roads are not independent distractors, so its answers do not go into the map-size table.

| stage (one job, 10 GB host limit) | own map (7.5 km) | 100 km (108) | 300 km (308) | 1,000 km (1,008) |
|---|---|---|---|---|
| map triples | 4.6 M | 120.8 M | 353.3 M | 1,167 M |
| entries kept (quota 256) | 3.6 M | 46.1 M | 97.3 M | 209.7 M |
| landmark extraction of the map scans (front-end, GPU) | about 19 s per km (see below) | | | |
| triple enumeration and stop list (one processor thread) | 3.7 s per km (10 maps, 56 km) | | | |
| joint landmark map from the parts | - | 2.4 s | - | 42.5 s |
| quota table: grid / counts / selection / sort and write | 0 / 0 / 1 / 2 s | 17 / 13 / 28 / 28 s | 19 / 29 / 91 / 76 s | 20 / 80 / 162 / 99 s |
| quota table, total | 3 s (0.4 s/km) | 86 s (0.80 s/km) | 215 s (0.70 s/km) | 362 s (0.36 s/km) |
| load to the GPU (stored table, no stored descriptors) | 0.9 s | 7.6 s | 12.3 s | 172 s (cold disk cache) |
| peak host memory of the build | - | - | - | 10.8 GB resident (see below) |
| table file on disk (16 bytes per entry) | 0.07 GB | 0.79 GB | 1.6 GB | 3.4 GB |

Full build per km of new map (stages that a new map needs once): landmark extraction about 19 s, enumeration 3.7 s,
quota table 0.4 to 0.8 s, load 0.1 to 0.2 s: about 23 s per km on this workstation, or 6.4 hours for 1,000 km of new
roads. Extraction and enumeration take 97% of it; both are per part and can run in parallel (the parts are independent).
The table itself (all passes) takes 6 minutes at 1,000 km. Extraction time: one Boreas part of the plan (1,093 frames,
2.7 km) in 53 s, scan reading included. The 1,000 km build ran in the 10 GB memory limit (`mem_run.sh 10`) without a
kill; `time -v` reports 10.8 GB maximum resident size, which counts the file pages of the memory-mapped part caches.
The largest array of the build is the joint landmark map (30 M objects with their observations, 3.1 GB on disk), not the
table: the table passes hold one chunk of 4 M triples, the sub-cell counts and one sort bucket. The temporary file of the
kept entries (24 bytes per entry, 5 GB at 1,000 km) goes to the T9 disk (`--tmpdir`).

### 12.3 Lower-memory forms (task 3)

All forms read the same entries (except the quota of 128). Bytes per stored entry on the GPU: 12 (map triple) + 4
(original row) + 20 (f32 descriptors), 10 (16-bit descriptors) or 0 (no stored descriptors: the descriptor is computed
from the three map objects in the radius test, with the same float32 operations, so the answers do not change). Time =
the engine call per query (lookup, fits, votes, decision; front-end not included), median / 90th percentile of 400
queries under the exclusive GPU lock. Found / near / wrong / distractor: frozen pair (theta, delta) of the set. The
1,000 km rows are the build and memory test map of 12.2 (400 queries; not a map-size result).

| form | n0526 step (km) | found / near / wrong / distractor | GPU memory | GPU bytes per km | ms median / p90 |
|---|---|---|---|---|---|
| quota 256, f32 descriptors | 100 (108) | 701 / 0 / 0 / 0 | 1.83 GB | 17.0 MB | 10.8 / 12.4 |
| quota 256, 16-bit descriptors | 100 (108) | 705 / 0 / 0 / 0 | 1.37 GB | 12.8 MB | 10.4 / 11.9 |
| quota 256, no stored descriptors | 100 (108) | 701 / 0 / 0 / 0 | 0.91 GB | 8.5 MB | 16.2 / 18.3 |
| quota 128, f32 descriptors | 100 (108) | 655 / 0 / 0 / 0 | 1.52 GB | 14.1 MB | 7.5 / 8.3 |
| quota 256, f32 descriptors | 300 (308) | 621 / 0 / 0 / 0 | 3.92 GB | 12.7 MB | 11.4 / 12.9 |
| quota 256, 16-bit descriptors | 300 (308) | 620 / 0 / 0 / 0 | 2.95 GB | 9.6 MB | 11.1 / 12.5 |
| quota 256, no stored descriptors | 300 (308) | 621 / 0 / 0 / 0 | 1.97 GB | 6.4 MB | 19.8 / 21.8 |
| quota 128, f32 descriptors | 300 (308) | 562 / 0 / 0 / 0 | 3.18 GB | 10.3 MB | 7.9 / 8.8 |
| quota 256, f32 descriptors | 1,000 test (1,008) | 207 / 0 / 0 / 0 (of 400) | 8.78 GB | 8.7 MB | not run (no margin) |
| quota 256, 16-bit descriptors | 1,000 test (1,008) | 208 / 0 / 0 / 0 (of 400) | 6.68 GB | 6.6 MB | 11.8 / 13.2 |
| quota 256, no stored descriptors | 1,000 test (1,008) | 207 / 0 / 0 / 0 (of 400) | 4.59 GB | 4.6 MB | 24.6 / 26.6 |

k13 at 100 km: f32 9.0 / 10.0 ms (1.37 GB), 16-bit 8.9 / 9.9 ms (1.03 GB), none 13.5 / 15.4 ms (0.68 GB), quota 128 7.3 /
8.0 ms (1.15 GB); found 420 / 420 / 420 / 418, wrong 2 / 2 / 2 / 0 (frozen pair). The f32 and no-descriptor forms give
equal answers at every step; the 16-bit form changes a few answers (n0526: +2 at own, +4 at 100 km, -1 at 300 km; no
wrong answer); the quota of 128 loses 6% (100 km) to 10% (300 km) of the found answers on n0526.

The GPU memory of the map grows slower than the map: per km it falls from 17 MB (100 km) to 4.6 MB (1,000 km, no stored
descriptors), because the quota caps the full sub-cells. With 10 GB for the method: f32 needs 8.8 GB at 1,000 km (no
margin); 16-bit 6.7 GB (3.3 GB margin); no stored descriptors 4.6 GB (5.4 GB margin).

**Recommended form: quota table of 256 per sub-cell without stored descriptors** for the map-size run. It gives the
answers of the f32 form (so the rule-A statistics of the frozen design stay valid), and it holds 1,000 km in 4.6 GB.
Its cost is time: +50% engine time at 100 km and 24.6 ms per query at 1,000 km (11.8 ms with 16-bit descriptors). The
16-bit form is the faster option when 6.7 GB at 1,000 km is acceptable; it changes a few answers, so it needs its own
rule-A statistics before use. The quota of 128 is rejected (found answers lost).

Times are valid in this sense: the exclusive lock kept the other agents' jobs off the GPU; `nvidia-smi` showed only
two idle desktop processes (0.4 and 0.2 GB) and no CFD job when checked; it was not logged per run.

### 12.4 Table on disk or in host memory (task 4)

Replay of the sub-cell ranges that 200 real queries read (n0526 at 100 km, quota table of 256 per sub-cell; the cell
and sub-cell rule of the kernel; `scripts/scale_lookup/disk_replay.py`). A query touches 53,480 distinct sub-cells
(median), that is 8.3 M stored entries or 266 MB when an entry is a 32-byte record (12 bytes of map triple, 20 bytes
of descriptor); each sub-cell is read once per query (the GPU reads a sub-cell once per probe: 28.5 M entry reads).

| where the table is | ms per query (median, 100 queries) |
|---|---|
| GPU memory (the lookup stage of the method, exclusive lock) | **3.2** (whole engine call 12.8) |
| host memory (pinned), the touched ranges gathered on the processor and copied to the GPU | **264** |
| NVMe file, O_DIRECT reads (no page cache), 1 / 8 / 32 parallel readers | 7,875 / 2,007 / **1,641** |

The table on disk is about 500 times slower than in GPU memory, and in host memory about 80 times slower (the gather
of 8.3 M scattered entries on the processor dominates; the copy of 266 MB takes about 10 ms). The touched sub-cells
are spread over the whole table, so a cache of the table does not help a single query; only a smaller table does.


## 13. Map-size run of the final design (task 5)

Final design: the sub-cell index (edge r = 0.8 m, 32 sub-cells per cell), the quota table of 256 entries per sub-cell
without stored descriptors (section 12), the decision by rule A (tail model of the best count and of the lead from the
map-only runs of the own map, `bench.py nullstat --design q256`; level 1e-3 on both). The frozen pair (theta, delta) of
the set is printed beside it. Found = within 2 m and 5 deg; wrong = beyond 15 m; near = between. Form 1: answers on the
positives (a map entry within 5 m), right by place (5 m) / by pose, (W) = wrong answers on positives. Chain time = landmark
extraction of the query scan (front-end, GPU) + engine call (lookup, fits, votes, decision), median and 90th percentile
of 400 queries under the exclusive GPU lock; the scan read from disk is not included. GPU = memory of the loaded map.

### 13.1 Development query sets (k13, n0526; 1,000 queries each)

The maps of the earlier sections: unique distractor km of the old study plan; the 300 km map is the 100 km map plus
the mirrored copies of its parts, twice (100 km mirrored, 100 km repeated mirrored copies).

| set | step | km total / unique / mirrored / repeated | entries stored | rule A: found / near / wrong / distractor | pair: found / near / wrong / distractor | form 1, rule A: place / pose (W) of positives | out-of-map answers (rule A / pair) | ms chain median / p90 (front-end + engine) | GPU GB |
|---|---|---|---|---|---|---|---|---|---|
| k13 | own | 1.2 / 1.2 / 0 / 0 | 1.0 M | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 389 / 389 (0) of 390 | | 9.8 / 11.0 (4.1 + 5.8) | 0.02 |
| k13 | 10 | 11 / 11 / 0 / 0 | 5.8 M | 429 / 0 / 0 / 0 | 432 / 0 / 0 / 0 | 389 / 389 (0) of 390 | | 12.4 / 14.4 (4.0 + 8.3) | 0.37 |
| k13 | 30 | 31 / 31 / 0 / 0 | 14.3 M | 425 / 0 / 0 / 0 | 428 / 0 / 1 / 0 | 388 / 388 (0) of 390 | | 14.6 / 16.8 (4.0 + 10.7) | 0.28 |
| k13 | 100 | 101 / 101 / 0 / 0 | 34.5 M | 418 / 0 / 0 / 0 | 420 / 0 / 2 / 0 | 387 / 387 (0) of 390 | | 17.1 / 18.9 (4.0 + 13.2) | 0.68 |
| k13 | x10 / x30 / x100 | 10 / 30 / 100 unique | 5.3 / 13.9 / 34.2 M | | | | 0 / 0, 0 / 0, 0 / 0 | | |
| n0526 | own | 7.5 / 7.5 / 0 / 0 | 3.6 M | 778 / 0 / 0 / 0 | 790 / 2 / 0 / 0 | 749 / 749 (0) of 901 | | 46.4 / 72.5 (36.0 + 9.9) | 0.08 |
| n0526 | 10 | 18 / 18 / 0 / 0 | 8.9 M | 758 / 0 / 0 / 0 | 770 / 1 / 0 / 0 | 730 / 730 (0) of 901 | | 49.1 / 73.8 (37.3 + 12.1) | 0.82 |
| n0526 | 30 | 38 / 38 / 0 / 0 | 19.8 M | 736 / 0 / 0 / 0 | 740 / 0 / 0 / 0 | 706 / 706 (0) of 901 | | 48.4 / 69.5 (34.0 + 14.2) | 0.39 |
| n0526 | 100 | 108 / 108 / 0 / 0 | 46.1 M | 691 / 0 / 0 / 0 | 701 / 0 / 0 / 0 | 662 / 662 (0) of 901 | | 50.3 / 71.7 (34.0 + 15.9) | 0.91 |
| n0526 | 300 | 308 / 108 / 100 / 100 | 97.3 M | 616 / 0 / 0 / 0 | 621 / 0 / 0 / 0 | 592 / 592 (0) of 901 | | 54.6 / 77.0 (34.5 + 19.7) | 1.97 |
| n0526 | x10 / x30 / x100 | 10 / 30 / 100 unique | 6.5 / 18.2 / 45.1 M | | | | 0 / 1, 0 / 0, 0 / 0 | | |

With rule A, no query of the development sets gives a wrong or near answer at any map size, and no out-of-map run gives
an answer. The found answers fall from 444 to 418 (k13, own map to 101 km) and from 778 to 616 (n0526, own map to 308
km). The engine time grows from 5.8 to 13.2 ms (k13) and from 9.9 to 19.7 ms (n0526); the front-end takes 4 ms per k13
scan and 34 to 37 ms per n0526 scan. The frozen pair finds 0 to 12 more answers but gives 3
wrong answers (k13, 30 and 100 km) and 1 out-of-map answer (n0526, x10). GPU memory of the map: at most 2 GB to 308 km.
The 0.37 GB at k13 10 km (more than at 30 km) is as measured; the stored table there is 0.1 GB.

### 13.2 Test query sets (kitti00, dcc02, nclt0204; one run)

One run, 2026-12-08 22:00 to 2026-12-09 02:30; nothing was changed after the look. Rule-A statistics: map-only runs on
the own map of each set (`null/t_<set>_q256.npz`). Joint maps: the parts of `baseline_scale/plan_1000.json` after the
split of 18:20, in its order (landmark parts built by the baseline agent, each step's cut last part as a real part;
mirrored parts reuse the landmark part, y -> -y). Km: own map + plan step (unique / mirrored / repeated of the plan's
`km_by_kind`). 1,000 queries per set.

| set | step | km total / unique / mirrored / repeated | entries stored | rule A: found / near / wrong / distractor | pair: found / near / wrong / distractor | form 1, rule A: place / pose (W) of positives | out-of-map answers (rule A / pair) | ms chain median / p90 (front-end + engine) | GPU GB |
|---|---|---|---|---|---|---|---|---|---|
| kitti00 | own | 2.3 / 2.3 / 0 / 0 | 1.3 M | 560 / 0 / 0 / 0 | 575 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 11.4 / 13.3 (4.0 + 7.4) | 0.03 |
| kitti00 | 10 | 12 / 12 / 0 / 0 | 6.4 M | 556 / 0 / 0 / 0 | 566 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 14.6 / 17.0 (3.8 + 10.7) | 0.73 |
| kitti00 | 30 | 32 / 32 / 0 / 0 | 12.6 M | 553 / 0 / 0 / 0 | 563 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 16.4 / 18.5 (4.0 + 12.4) | 0.26 |
| kitti00 | 100 | 102 / 102 / 0 / 0 | 35.1 M | 548 / 0 / 0 / 0 | 556 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 18.9 / 20.7 (3.8 + 15.1) | 0.73 |
| kitti00 | 316 | 318.3 / 152.8 / 150.5 / 15.0 | 70.4 M | 542 / 0 / 0 / 0 | 547 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 21.9 / 23.7 (3.9 + 17.9) | 1.52 |
| kitti00 | x10 / x30 / x100 / x316 | 10 / 30 / 100 / 316 | 5.7 / 12.1 / 34.8 / 70.2 M | | | | 0 / 0 at every step | | |
| dcc02 | own | 4.9 / 4.9 / 0 / 0 | 3.8 M | 208 / 668 / 0 / 0 | 211 / 670 / 0 / 0 | 622 / 207 (116) of 790 | | 10.4 / 12.5 (3.8 + 6.6) | 0.08 |
| dcc02 | 10 | 15 / 15 / 0 / 0 | 7.0 M | 211 / 663 / 0 / 0 | 212 / 667 / 0 / 0 | 627 / 211 (114) of 790 | | 13.1 / 15.8 (4.2 + 8.5) | 0.62 |
| dcc02 | 30 | 35 / 35 / 0 / 0 | 13.0 M | 209 / 654 / 0 / 0 | 213 / 659 / 0 / 0 | 622 / 209 (115) of 790 | | 14.4 / 16.9 (4.2 + 9.9) | 0.26 |
| dcc02 | 100 | 105 / 105 / 0 / 0 | 34.4 M | 208 / 643 / 0 / 0 | 213 / 657 / 0 / 0 | 618 / 208 (112) of 790 | | 15.7 / 18.1 (3.8 + 11.8) | 0.72 |
| dcc02 | 316 | 320.9 / 193.3 / 127.6 / 0 | 71.0 M | 206 / 618 / 0 / 0 | 209 / 629 / 0 / 0 | 600 / 206 (113) of 790 | | 18.7 / 21.8 (4.0 + 14.5) | 1.53 |
| dcc02 | x10 / x30 / x100 / x316 | 10 / 30 / 100 / 316 | 4.4 / 11.1 / 33.0 / 70.1 M | | | | 0 / 0 at every step | | |
| nclt0204 | own | 7.6 / 7.6 / 0 / 0 | 3.6 M | 874 / 1 / 0 / 0 | 879 / 1 / 0 / 0 | 819 / 818 (0) of 927 | | 40.4 / 66.3 (31.3 + 9.0) | 0.08 |
| nclt0204 | 10 | 18 / 18 / 0 / 0 | 9.4 M | 873 / 1 / 0 / 0 | 870 / 1 / 0 / 0 | 819 / 818 (0) of 927 | | 42.6 / 69.1 (31.1 + 11.5) | 0.19 |
| nclt0204 | 30 | 38 / 38 / 0 / 0 | 16.7 M | 863 / 1 / 0 / 0 | 865 / 1 / 0 / 0 | 809 / 808 (0) of 927 | | 46.7 / 73.7 (31.4 + 15.2) | 0.34 |
| nclt0204 | 100 | 108 / 108 / 0 / 0 | 42.6 M | 851 / 1 / 0 / 0 | 851 / 1 / 0 / 0 | 795 / 794 (0) of 927 | | 48.2 / 73.9 (31.1 + 17.1) | 0.87 |
| nclt0204 | 316 | 323.6 / 192.8 / 130.8 / 0 | 83.5 M | 816 / 1 / 0 / 0 | 814 / 1 / 0 / 0 | 768 / 767 (0) of 927 | | 49.5 / 77.5 (31.7 + 18.0) | 1.76 |
| nclt0204 | x10 / x30 / x100 / x316 | 10 / 30 / 100 / 316 | 7.2 / 15.1 / 41.4 / 82.8 M | | | | 0 / 0 at every step | | |

Plan composition at 316 km (without the own map): kitti00 150.5 unique + 150.5 mirrored + 15.0 repeated; dcc02 188.4
unique + 127.6 mirrored; nclt0204 185.2 unique + 130.8 mirrored.

Result: with rule A, no wrong answer, no distractor answer and no out-of-map answer on the three test sets at any map
size to 316 km. Found answers from the own map to 316 km: kitti00 560 to 542 (-3%), dcc02 208 to 206 (near 668 to 618),
nclt0204 874 to 816 (-7%). The dcc02 answers are mostly near (right place, pose error above 2 m or 5 deg), as with D1
(section 10). The frozen pair finds 0 to 15 more answers and gives no false answer here. Full chain at 316 km: 22 ms
(kitti00), 19 ms (dcc02), 50 ms (nclt0204, of which 32 ms front-end on the NCLT scans); GPU memory of the map at most
1.8 GB.

**Time against memory at 316 km** (same 400 queries, exclusive lock; the answers of the two forms are equal for every
query, all fields, on all three sets):

| set | no stored descriptors: ms chain median / p90 (front-end + engine), GPU GB | f32 descriptors stored: ms chain, GPU GB |
|---|---|---|
| kitti00 | 21.9 / 23.7 (3.9 + 17.9), 1.52 | 14.8 / 16.0 (3.8 + 11.0), 2.92 |
| dcc02 | 18.7 / 21.8 (4.0 + 14.5), 1.53 | 14.0 / 15.7 (4.2 + 9.5), 2.95 |
| nclt0204 | 49.5 / 77.5 (31.7 + 18.0), 1.76 | 42.8 / 68.4 (31.9 + 10.9), 3.43 |

The stored descriptors save 5 to 7 ms of engine time per query (35 to 40% of the engine) for 1.4 to 1.7 GB more GPU
memory at 316 km; at 1,000 km (section 12.3) the difference is 4.6 against 8.8 GB.

### 13.3 Test query sets at 1,000 km (plan step '1000', added 2026-12-09 00:27)

Composition (without the own map), km: dcc02 188.4 unique + 183.4 mirrored + 353.9 Argoverse 2 + 274.3 Argoverse 2
mirrored; nclt0204 185.2 unique + 161.6 mirrored + 353.9 Argoverse 2 + 299.3 Argoverse 2 mirrored; kitti00 150.5
unique + 150.5 mirrored + 353.9 Argoverse 2 + 330.1 Argoverse 2 mirrored + 15.0 repeated. Below, "unique"
counts the Argoverse 2 km with the unique km, "mirrored" both mirrored kinds. Same design, same rule-A statistics,
one run.

| set | step | km total / unique / mirrored / repeated | entries stored | rule A: found / near / wrong / distractor | pair: found / near / wrong / distractor | form 1, rule A: place / pose (W) of positives | out-of-map answers (rule A / pair) | ms chain median / p90 (front-end + engine) | GPU GB |
|---|---|---|---|---|---|---|---|---|---|
| dcc02 | 1,000 | 1004.9 / 547.2 / 457.7 / 0 | 211.5 M | 188 / 556 / 0 / 0 | 196 / 573 / 0 / 0 | 568 / 188 (106) of 790 | | 27.3 / 30.1 (3.9 + 23.5) | 4.80 |
| dcc02 | x1,000 | 1000.0 / 542.3 / 457.7 / 0 | 211.2 M | | | | 0 / 0 | | 4.79 |
| nclt0204 | 1,000 | 1007.6 / 546.7 / 460.9 / 0 | 220.2 M | 721 / 2 / 0 / 0 | 715 / 1 / 0 / 0 | 686 / 684 (0) of 927 | | 56.9 / 83.8 (32.2 + 25.2) | 4.97 |
| nclt0204 | x1,000 | 1000.0 / 539.1 / 460.9 / 0 | 219.9 M | | | | 0 / 0 | | 4.97 |
| kitti00 | 1,000 | 1002.3 / 506.7 / 480.6 / 15.0 | 217.2 M | 529 / 0 / 0 / 0 | 536 / 0 / 0 / 0 | 507 / 507 (0) of 507 | | 28.5 / 29.8 (3.9 + 24.6) | 4.92 |
| kitti00 | x1,000 | 1000.0 / 504.4 / 480.6 / 15.0 | 217.1 M | | | | 0 / 0 | | 4.92 |

Time against memory at 1,000 km (400 queries, exclusive lock; equal answers for every query in both forms):

| set | no stored descriptors: ms chain (front-end + engine), GPU GB | f32 descriptors stored: ms chain, GPU GB |
|---|---|---|
| dcc02 | 27.3 / 30.1 (3.9 + 23.5), 4.80 | 15.5 / 17.0 (3.8 + 11.7), 9.03 |
| nclt0204 | 56.9 / 83.8 (32.2 + 25.2), 4.97 | 42.8 / 69.7 (31.6 + 11.6), 9.38 |
| kitti00 | 28.5 / 29.8 (3.9 + 24.6), 4.92 | 15.5 / 16.4 (3.8 + 11.7), 9.26 |

At 1,000 km the f32 form saves 12 to 14 ms of engine time (half the engine) but needs 9.0 to 9.4 GB of the 10 GB of
the method; the form without stored descriptors needs 4.8 to 5.0 GB. Result over the three test sets from the own
map to 1,000 km: with rule A no wrong answer, no distractor answer and no out-of-map answer at any step. Build of the 1,000 km tables from the parts
(dcc02): joint landmark map 22 s, quota table 335 s (1,103 M triples, 211.5 M kept); host memory within the 10 GB limit.
The map load needed one change for the 10 GB limit: the number of map views is counted without building the views
(`ours_engine.n_boreas_views`, equal value; section 8 change record).


## 14. 16-bit table form with an exact test near the radius (2026-12-09; development query sets)

Branch `next/table16` (from `devel` at f05dadb). Goal: the speed of the stored float32 descriptors with clearly less
than 9.3 GB of GPU memory at 1,000 km.

### 14.1 Why the plain 16-bit form changes answers

The form `f16` of section 12.3 stores each descriptor number as a half float: 11 significant bits, so the coding
error grows with the value. The descriptor numbers span 42 to 74 m per dimension on these maps (lengths and offsets
of the triples, tens of metres); a half float has steps of 16 mm between 16 and 32 m and 31 mm between 32 and 64 m,
so a stored number is off by up to 8 to 16 mm, 25 times the error of the fixed-point codes below.
Every map triple whose float32 distance to a probe lies within about 1 cm of the radius (0.8 m) can then fall on the
other side of the radius test. The candidate set changes, so votes and counts change in every query (1,000 of 1,000
rows differ from the f32 form), and a few answers change (n0526: 792 / 705 found against 790 / 701 at the own map /
100 km, frozen pair).

### 14.2 The form `x16`

Lookup option `fmt=x16` (sub-cell layout of triples; off by default; `gpu/lookup_inplace.py` `_store_x16`, kernel FMT 5
in `gpu/cuda/lookup_inplace.cu`):
- Store: each of the five numbers as int16 fixed point, value = mid + code x step per dimension (step = largest range /
  65,000; 0.64 to 1.13 mm on these maps). 10 bytes per stored entry instead of 20. The codes come from the float32
  descriptors that the form without stored descriptors computes (`ip_store_desc`), in two passes over chunks of 16 M
  entries (range, then codes), so no full float32 copy is held on the GPU.
- Coding error: measured at the store on every entry with the float32 operations of the kernel; the largest error of
  each dimension (0.32 to 0.57 mm) x 1.01 + 1e-7 m is the bound e_d.
- Radius test: from the 16-bit value v and the probe q, per dimension a = |v - q|; the squared distance lies between
  sum(max(a - e_d, 0)^2) and sum((a + e_d)^2). If the upper bound x (1 + 1e-4) is below r^2, the pair is in; if the
  lower bound x (1 - 1e-4) is above r^2, it is out (the factor covers the float32 rounding of the bounds and of the
  exact test, below 1e-6). Otherwise the pair is tested exactly: the descriptor is computed from the three map objects
  and tested as in the form without stored descriptors (the float32 values of the f32 form).
So the pairs are those of the f32 form by construction; the map thresholds (rule A statistics) stay valid. Option
`fmt=x16c` is the same test and counts the tested entries and the exact tests (measurement only).

### 14.3 Equal answers (development queries)

Every row (answer pose, scores, pick, lead, top groups, votes, counts) of the x16 run against the stored f32 run
(`_q256`) and the run without stored descriptors (`_fin`) of the same step; 1,000 queries per step. The 1,000 km step of
n0526 runs on the stored joint map of the test set nclt0204 (`ours_u_t_nclt0204_j1000`; own map NCLT 2012-01-15, the
map of n0526; step name `tj1000`). The 300 km map (`jm300`) is the map of section 12 built again from its parts (the
union cache was deleted); its f32 and none runs were made again on it.

| set | step (km) | rows differing: x16 / f32 | x16 / none | found / near / wrong / distractor, rule A (f32 = x16) | frozen pair (f32 = x16) | entries tested exactly (x16c, 400 queries) |
|---|---|---|---|---|---|---|
| k13 | own (1.2) | 0 of 1,000 | 0 of 1,000 | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | - |
| k13 | 100 (101) | 0 of 1,000 | 0 of 1,000 | 418 / 0 / 0 / 0 | 420 / 0 / 2 / 0 | 0.052% (8.4 M of 16.3 G) |
| k13 | x100 (100) | 0 of 1,000 | 0 of 1,000 | 0 out-of-map | 0 out-of-map | - |
| n0526 | own (7.5) | 0 of 1,000 | 0 of 1,000 | 778 / 0 / 0 / 0 | 790 / 2 / 0 / 0 | - |
| n0526 | 100 (108) | 0 of 1,000 | 0 of 1,000 | 691 / 0 / 0 / 0 | 701 / 0 / 0 / 0 | 0.060% (12.8 M of 21.3 G) |
| n0526 | 300 (308) | 0 of 1,000 | 0 of 1,000 | 616 / 0 / 0 / 0 | 621 / 0 / 0 / 0 | 0.060% (14.0 M of 23.6 G) |
| n0526 | x100 (100) | 0 of 1,000 | 0 of 1,000 | 0 out-of-map | 0 out-of-map | - |
| n0526 | 1,000 (1,008) | 0 of 1,000 | 0 of 1,000 | 525 / 0 / 0 / 0 | 524 / 0 / 0 / 0 | 0.083% (21.2 M of 25.6 G) |

About 0.05 to 0.08% of the entry tests need the exact test (21,000 to 53,000 per query). Unit test:
`tests/test_gpu_scale.py::test_x16_same_candidates` (the same candidates and result as f32 on the test scene).

### 14.4 Time and memory, full chain (joined code)

`scripts/runtime/scale_chain.py` (docs/runtime_cuda.md section 11: GPU front-end (A), speed options `fast_nms`,
`lmrule_only`, `lm_counts`, `regroup_f32`, `fit_once`, `overlap`, `views_one_wait`; rule A), 400 development queries,
1 warm-up and 3 timed runs per query, median per query; median / 90% value over the queries. Time from the scan in
host memory to the decision (front-end, triples, lookup, fits and vote, groups, count check, rule A); not the scan read
nor the map load. One exclusive GPU lock request per set and step (2026-12-09 13:18-13:27); before each run the only
other GPU processes were two idle desktop programs (0.4 and 0.2 GB), GPU use 0%. In all 18 runs the live landmarks and
every answer equal the stored run (400 of 400). GPU GB = GPU memory allocated by the map load.

| set | step (km) | table form | front-end ms | engine ms | total ms | GPU GB |
|---|---|---|---|---|---|---|
| k13 | own (1.2) | f32 | 3.5 / 4.5 | 3.8 / 4.3 | **7.3** / 8.4 | 0.04 |
| k13 | own (1.2) | x16 | 3.4 / 4.3 | 3.9 / 4.3 | **7.3** / 8.2 | 0.03 |
| k13 | own (1.2) | none | 3.4 / 4.2 | 4.8 / 5.6 | **8.1** / 9.1 | 0.02 |
| k13 | 100 (101) | f32 | 3.5 / 4.6 | 5.9 / 6.4 | **9.3** / 10.6 | 1.37 |
| k13 | 100 (101) | x16 | 3.2 / 3.9 | 5.9 / 6.4 | **9.1** / 9.9 | 1.03 |
| k13 | 100 (101) | none | 3.4 / 4.4 | 10.1 / 11.4 | **13.4** / 14.9 | 0.68 |
| n0526 | own (7.5) | f32 | 3.0 / 3.8 | 4.8 / 5.5 | **7.8** / 8.8 | 0.15 |
| n0526 | own (7.5) | x16 | 3.0 / 3.5 | 4.8 / 5.6 | **7.8** / 8.7 | 0.11 |
| n0526 | own (7.5) | none | 3.0 / 3.6 | 7.4 / 9.3 | **10.5** / 12.2 | 0.08 |
| n0526 | 100 (108) | f32 | 3.0 / 3.6 | 6.4 / 7.0 | **9.3** / 10.3 | 1.83 |
| n0526 | 100 (108) | x16 | 3.0 / 3.7 | 6.6 / 7.3 | **9.6** / 10.5 | 1.37 |
| n0526 | 100 (108) | none | 3.0 / 4.0 | 11.9 / 13.5 | **15.0** / 16.8 | 0.91 |
| n0526 | 300 (308) | f32 | 2.9 / 3.7 | 6.8 / 7.4 | **9.7** / 10.7 | 3.92 |
| n0526 | 300 (308) | x16 | 2.9 / 3.7 | 6.9 / 7.6 | **9.9** / 10.7 | 2.95 |
| n0526 | 300 (308) | none | 3.2 / 4.1 | 15.2 / 16.7 | **18.5** / 19.8 | 1.97 |
| n0526 | 1,000 (1,008) | f32 | 3.0 / 3.5 | 7.0 / 7.5 | **9.9** / 10.8 | 9.38 |
| n0526 | 1,000 (1,008) | x16 | 3.1 / 4.0 | 7.3 / 7.9 | **10.4** / 11.6 | 7.17 |
| n0526 | 1,000 (1,008) | none | 3.1 / 3.9 | 20.2 / 21.4 | **23.3** / 24.7 | 4.97 |

At 1,000 km the x16 form costs 0.5 ms (5%) more than f32 and saves 2.2 GB (7.17 against 9.38 GB; 2.8 GB margin to
the 10 GB of the method); the form without stored descriptors needs 2.2 GB less again but takes 2.2 times as long.

### 14.5 Recommendation (before the 8-bit form; see 14.6)

**The form for the paper: x16** (quota table of 256 per sub-cell, 16-bit fixed-point descriptors with the exact test
near the radius). It gives the answers of the float32 form for every query (so the rule-A statistics and every result
of section 13 hold for it unchanged), runs within 5% of the float32 form (10.4 against 9.9 ms at 1,000 km, full chain),
and holds a 1,000 km map in 7.2 GB. Storage per kept triple on the GPU: 12 (triple) + 4 (row) + 10 (descriptor) = 26
bytes. A further step, not done: 8-bit codes relative to the sub-cell (the `rel8` storage) with the same exact test,
about 5.6 GB at 1,000 km, at the cost of more exact tests.


### 14.6 8-bit form `x8` (user request of 2026-12-09)

Lookup option `fmt=x8` (off by default; `gpu/lookup_inplace.py` `_store_x8`, kernel FMT 7, counting form `x8c` = FMT 8).
Form built: **8-bit offset inside the sub-cell** for all five numbers. The sub-cell key fixes each number to an interval
of one edge (0.8 m); the code is the position in that interval in 256 steps of 3.1 mm, value = corner + (code + 0.5) x
0.8 m / 256 (the decoding of the earlier `rel8` storage, with the corner as the kernel computes it). A plain 8-bit code
of the absolute value was not built: with ranges of 42 to 74 m its step would be 16 to 29 cm, so most pairs would need
the exact test. Coding error measured at the store: at most 1.56 to 1.57 mm per number (x16: 0.32 to 0.57 mm). The
radius test is that of x16 (bounds from the code and the measured error; the exact test from the three map objects
for the pairs that the bounds do not decide), so the pairs are those of the f32 form by construction. One pass over
chunks of 16 M entries at the load.

Equal answers, development queries (1,000 per step; every row: pose, scores, pick, lead, top groups, votes, counts):

| set | step (km) | x8 rows differing from f32 / from none | rule A, found / near / wrong / distractor (f32 = x8) | frozen pair (f32 = x8) | entries tested exactly, x16 / x8 (400 queries) | GPU GB, x16 / x8 |
|---|---|---|---|---|---|---|
| k13 | own (1.2) | 0 / 0 of 1,000 | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 0.063% / 0.289% | 0.03 / 0.03 |
| k13 | 100 (101) | 0 / 0 of 1,000 | 418 / 0 / 0 / 0 | 420 / 0 / 2 / 0 | 0.052% / 0.218% | 1.03 / 0.86 |
| k13 | x100 (100) | 0 / 0 of 1,000 | 0 out-of-map | 0 out-of-map | - | 1.02 / 0.85 |
| n0526 | own (7.5) | 0 / 0 of 1,000 | 778 / 0 / 0 / 0 | 790 / 2 / 0 / 0 | 0.063% / 0.267% | 0.11 / 0.10 |
| n0526 | 100 (108) | 0 / 0 of 1,000 | 691 / 0 / 0 / 0 | 701 / 0 / 0 / 0 | 0.060% / 0.231% | 1.37 / 1.14 |
| n0526 | 300 (308) | 0 / 0 of 1,000 | 616 / 0 / 0 / 0 | 621 / 0 / 0 / 0 | 0.060% / 0.229% | 2.95 / 2.46 |
| n0526 | x100 (100) | 0 / 0 of 1,000 | 0 out-of-map | 0 out-of-map | - | 1.34 / 1.12 |
| n0526 | 1,000 (1,008) | 0 / 0 of 1,000 | 525 / 0 / 0 / 0 | 524 / 0 / 0 / 0 | 0.083% / 0.223% | 7.17 / 6.07 |

Full chain of x8 (as 14.4: 400 queries, exclusive lock, 2026-12-09 16:15-16:19; before each run only the two idle
desktop programs on the GPU, GPU use 0%; answers and landmarks equal to the stored run, 400 of 400 in all six runs),
with the rows of 14.4 for comparison (measured 13:18-13:27):

| set | step (km) | f32 | x16 | x8 | none |
|---|---|---|---|---|---|
| k13 | own (1.2) | 7.3 ms, 0.04 GB | 7.3 ms, 0.03 GB | 7.4 / 8.3 ms, 0.03 GB | 8.1 ms, 0.02 GB |
| k13 | 100 (101) | 9.3 ms, 1.37 GB | 9.1 ms, 1.03 GB | 9.6 / 10.4 ms, 0.86 GB | 13.4 ms, 0.68 GB |
| n0526 | own (7.5) | 7.8 ms, 0.15 GB | 7.8 ms, 0.11 GB | 8.1 / 9.0 ms, 0.10 GB | 10.5 ms, 0.08 GB |
| n0526 | 100 (108) | 9.3 ms, 1.83 GB | 9.6 ms, 1.37 GB | 10.0 / 10.9 ms, 1.14 GB | 15.0 ms, 0.91 GB |
| n0526 | 300 (308) | 9.7 ms, 3.92 GB | 9.9 ms, 2.95 GB | 10.5 / 11.5 ms, 2.46 GB | 18.5 ms, 1.97 GB |
| n0526 | 1,000 (1,008) | 9.9 ms, 9.38 GB | 10.4 ms, 7.17 GB | **10.8** / 11.7 ms, **6.07 GB** | 23.3 ms, 4.97 GB |

(x8: median / 90% value; the others: median, 90% values in 14.4.) Front-end 2.9 to 3.4 ms in every form.

GPU bytes per kept triple: f32 36 (12 triple + 4 row + 20), x16 26, x8 21, none 16. At 1,000 km x8 needs 1.1 GB
less than x16 and 3.3 GB less than f32, for 0.4 ms more than x16 and 0.9 ms (9%) more than f32: about four times as
many pairs need the exact test (0.22 to 0.29% of the entry tests), and the corner of each sub-cell is computed.

**Verdict: 8 bits are enough.** x8 gives the f32 answers for every query and holds 1,000 km in 6.1 GB at 10.8 ms.
**Recommendation for the paper: x8** (21 bytes per kept triple); x16 is the choice only when 0.4 ms matters more than
1.1 GB.


## 15. Quota of the lookup table (user request of 2026-12-11)

User: "We should also have an ablation on the per-cell triplet count. So try with 512 as well. And measure runtime on
all of these lookups." Branch `next/acc8`. Development query sets only (k13, n0526); no test sequence was read.
Nothing in `src/` changed. Code `scripts/scale_lookup/quota.py`, `quota_build.sh`, `quota_gpu.sh`; timing rows with
`scripts/jetson/chain_bench.py` (`--quota`). Outputs `data/work/demos/quota/` (maps, tables, null, runs, diag,
`eval.json`, `table_answers.md`) and `data/work/demos/jetson/chain/quota/` (timing rows, `tables_quota.md`).

**What changes.** Only the quota Q (entries kept per sub-cell; design value 256): the table is built with the lookup
option `quota=Q` (`inplace:fmt=<form>,sub=1,quota=Q`) and the read cap per sub-cell is the same value (engine
`cell_cap = Q`, run variant `member=65536+ccap=Q`), so the lookup reads every stored entry. Everything else is the
frozen final design (U of the set, finer index with edge 0.8 m and 32 sub-cells, member room 65,536, count check,
rule A). Rule A of each quota: the map-only runs of the own map with the same quota and read cap: 256 the stored
`null/<set>_q256.npz`; 512 the stored `null/<set>_sub512.npz` (plain sub-cell layout with the read cap 512: it reads
exactly the entries the quota table of 512 keeps, section 12.1); 128 new (`quota/null/<set>_q128.npz`; 509 views of
the k13 map, 3,549 of the n0526 map).

**Maps.** k13: own, 100 km and x100 (the 100 km distractors without the own map) of sections 11-13, and 300 km built
here like n0526's (own map and the 100 km parts of the plan with mirrored copies, `bench.py joint` step `jm300`; 64
blocks, 253.8 M map triples). n0526: own, 100 km, x100, 300 km (`ours_u_n0526_jm300`) and 1,000 km (the joint map of
nclt0204, `ours_u_t_nclt0204_j1000`; own map NCLT 2012-01-15, the map of n0526). Tables: those of 128 and 256 of own,
100 km and x100 are the stored tables (linked); 512 was built at the first load; the tables of the joint maps were
built from their blocks (check: the table of 256 built so for n0526 at 300 km equals the stored one in every array).
At 1,000 km the parts' engine caches are no longer on disk, so the table of 128 was derived from the stored table of
256: the even selection keeps the entries floor(i n / 128) of a sub-cell of n entries, which are the entries j =
floor(i c / 128) of the table of 256 with c its count there (`quota.py derive`); checked: the derived tables of 128 of
n0526 300 km (76.7 M entries) and k13 300 km (58.7 M) equal the tables built from the blocks in every array.

**Not run.**
- k13 at 1,000 km: no map. Its 162 parts (plan_1000, kitti00/all) have no engine caches on disk; the build wrote 62
  of them (20.8 GB, 0.2-1.0 GB each) before I stopped it and deleted them; all would need about 55 GB of the shared
  disk (78-93 GB free while other agents ran).
- n0526 at 1,000 km with quota 512: the table needs the same part caches (it cannot be derived from the table of
  256). Memory need, estimated (not measured): at 300 km the table of 512 keeps 1.24 times the entries of 256; with
  the same ratio about 274 M entries x 21 bytes (x8) + 1.45 GB of the other map arrays = 7.2 GB, plus 1.24 GB of CuPy
  arrays: it would fit in 10 GB with x8. The blocker is the build, not the GPU memory.

**Table 15.1. Answers, all 1,000 queries per set** (rule A of the quota; found = 2 m and 5 deg, wrong = beyond 15 m,
distractor = answer outside the own-map box; out-of-map answers = answers on the x100 map, all false). Entries kept:
the quota table and its share of all map triples. Candidates: median per query. Right entries read (ORACLE, the
diagnosis of docs/scale_robust.md section 1, `robust_diag.py` with the quota; positives only): pooled share of the
right map entries that the lookup reads, and the medians read / in the map. Source "stored": the rows of sections
12-14 with the same quota and read cap (f32 or none: the same answers as x8 by construction); "this study": run here
with x8; where a stored row of the plain sub-cell layout with the read cap of 512 exists, it was compared.

| set | step | quota 128 / 256 / 512: found / near / wrong / distractor | out-of-map answers | entries kept | candidates per query | right entries read (ORACLE) | source |
|---|---|---|---|---|---|---|---|
| k13 | own | 444/0/0/0; 444/0/0/0; 442/0/0/0 | - | 0.9 / 1.0 / 1.0 M (82 / 91 / 96%) | 0.13 / 0.16 / 0.18 M | 0.941 / 0.970 / 0.990 (152 / 157 / 159 of 160) | stored / stored / this study (1,000 of 1,000 equal to the read-cap row) |
| k13 | 100 | 418/0/0/0; 418/0/0/0; 415/0/0/0 | - | 28.3 / 34.5 / 41.2 M (33 / 40 / 48%) | 0.73 / 1.24 / 1.98 M | 0.499 / 0.612 / 0.713 (82 / 100 / 118 of 160) | stored / stored / this study (1,000 of 1,000 equal) |
| k13 | 300 | 409/0/0/0; 416/0/0/0; 415/0/0/0 | - | 58.7 / 74.6 / 92.1 M (23 / 29 / 36%) | 0.85 / 1.56 / 2.74 M | 0.335 / 0.438 / 0.549 (54 / 72 / 91 of 160) | this study |
| k13 | x100 | - | 0 / 0 / 0 | 28.1 / 34.2 / 40.8 M | 0.72 / 1.23 / 1.97 M | - | stored / stored / this study (1,000 of 1,000 equal) |
| n0526 | own | 785/0/0/0; 778/0/0/0; 778/1/0/0 | - | 3.1 / 3.6 / 4.0 M (68 / 79 / 88%) | 0.53 / 0.80 / 1.09 M | 0.578 / 0.726 / 0.854 (14 / 18 / 22 of 26) | stored / stored / this study (1,000 of 1,000 equal) |
| n0526 | 100 | 647/0/0/0; 691/0/0/0; 704/0/0/0 | - | 37.3 / 46.1 / 56.2 M (31 / 38 / 46%) | 0.93 / 1.75 / 3.20 M | 0.155 / 0.226 / 0.320 (2 / 4 / 6 of 26) | stored / stored / this study (1,000 of 1,000 equal) |
| n0526 | 300 | 561/0/0/0; 616/0/0/0; 642/1/0/0 | - | 76.7 / 97.3 / 121.0 M (22 / 28 / 34%) | 1.00 / 1.91 / 3.62 M | 0.088 / 0.129 / 0.186 (1 / 2 / 3 of 26) | this study / stored / this study |
| n0526 | 1,000 | 464/0/0/0; 525/0/0/0; not run | - | 161.1 / 220.2 / - M (14 / 19 / - %) | 1.03 / 2.01 / - M | 0.051 / 0.065 / - (0 / 1 of 26) | this study (derived table) / stored / - |
| n0526 | x100 | - | 0 / 0 / 0 | 36.7 / 45.1 / 54.9 M | 0.93 / 1.73 / 3.17 M | - | stored / stored / this study (1,000 of 1,000 equal) |

**Table 15.2. Full chain per query, ms, median / 90% value, 400 queries** (the queries of the stored timing rows of
14.4 / 14.6; front-end (A) with the speed options; protocol of docs/runtime_cuda.md table 10.5a; one exclusive lock
window per set and step, 2026-12-11 16:49-17:16; processor 82-92% idle before and 76-85% during every row; front-end
2.7-2.9 ms in every row). Lookup = the lookup stage (CUDA events), median. GPU = map memory (torch) after the load,
GB; CuPy arrays beside it: own maps 0.02, 100 km 0.09-0.12, 300 km 0.27-0.34, 1,000 km 1.24 GB. Every row: 400 of 400
answers equal to the 1,000-query row of the same set, step and quota (table 15.1).

| set | step | form | quota 128: total (lookup), GPU GB | quota 256 | quota 512 |
|---|---|---|---|---|---|
| k13 | own | x8 | 6.9 / 7.7 (0.8), 0.03 | 7.2 / 7.9 (0.9), 0.03 | 7.2 / 7.9 (1.0), 0.03 |
| k13 | own | f32 | 6.6 / 7.2 (0.5), 0.04 | 6.4 / 7.0 (0.5), 0.04 | 6.6 / 7.2 (0.5), 0.04 |
| k13 | 100 | x8 | 8.1 / 8.6 (1.2), 0.72 | 9.2 / 10.0 (1.6), 0.86 | 10.8 / 12.0 (2.2), 0.99 |
| k13 | 100 | f32 | 7.6 / 8.1 (0.6), 1.15 | 8.4 / 9.0 (0.9), 1.37 | 9.8 / 11.1 (1.2), 1.61 |
| k13 | 300 | x8 | 8.3 / 9.0 (1.3), 1.55 | 9.9 / 10.6 (1.8), 1.89 | 12.2 / 13.3 (2.7), 2.26 |
| n0526 | own | x8 | 7.5 / 8.0 (1.1), 0.08 | 8.0 / 8.8 (1.2), 0.10 | 8.7 / 10.0 (1.5), 0.10 |
| n0526 | own | f32 | 7.0 / 7.5 (0.6), 0.13 | 7.4 / 8.0 (0.7), 0.15 | 7.9 / 8.9 (0.8), 0.16 |
| n0526 | 100 | x8 | 8.4 / 8.9 (1.3), 0.96 | 10.4 / 11.4 (1.9), 1.14 | 13.8 / 15.3 (3.1), 1.35 |
| n0526 | 100 | f32 | 8.2 / 8.7 (0.8), 1.52 | 9.7 / 10.4 (1.1), 1.83 | 12.5 / 13.8 (1.7), 2.20 |
| n0526 | 300 | x8 | 9.1 / 9.7 (1.5), 2.03 | 11.2 / 12.0 (2.2), 2.46 | 15.1 / 16.2 (3.5), 2.96 |
| n0526 | 1,000 | x8 | 8.7 / 9.2 (1.4), 4.83 | 10.6 / 11.2 (2.0), 6.07 | not run (no table) |

The x8 rows of 256 are within 0.7 ms of the stored values of 14.6 (n0526 1,000 km 10.6 against 10.8 ms; 300 km 11.2
against 10.5 ms).

**Reading.**
- **n0526 (few right entries per query, median 26 in the map):** the larger quota finds more at map size and the
  smaller one less: at 100 km 647 / 691 / 704 found (128 / 256 / 512), at 300 km 561 / 616 / 642, at 1,000 km 464 /
  525 / -. The share of right entries read follows the quota (100 km: 0.155 / 0.226 / 0.320). On the own map the
  smaller quota finds slightly more (785 / 778 / 778).
- **k13 (many right entries, median 160):** the quota hardly changes the answers: 444 / 444 / 442 own, 418 / 418 /
  415 at 100 km, 409 / 416 / 415 at 300 km.
- **False answers:** 0 wrong and 0 distractor answers in every row; 0 out-of-map answers on x100 for every quota; one
  near answer with quota 512 (n0526 own and 300 km).
- **Cost:** time and memory grow with the quota. x8 at 300 km (n0526): 9.1 / 11.2 / 15.1 ms and 2.03 / 2.46 / 2.96
  GB. 512 costs 3.4-3.9 ms more than 256 on n0526 at 100-300 km and 1.6-2.3 ms on k13; 128 saves 1.1-2.1 ms at
  100-1,000 km and 0.1-1.2 GB. The time goes into the lookup and the stages after it (candidates per query 1.0 /
  1.9 / 3.6 M at 300 km). The f32 rows show the same order (the form does not change the picture); f32 is 0.2-1.3 ms
  faster than x8 at 100 km and takes 0.4-0.85 GB more.

**Commands** (worktree of `next/acc8`; data of the main checkout; `$Q` = `env -u PYTHONPATH uv run python
scripts/scale_lookup/quota.py` under `mem_run.sh 10`)

    scripts/scale_lookup/quota_build.sh; scripts/scale_lookup/quota_build.sh rest   # k13 300 km map, tables, links
    $Q derive --qset n0526 --step 300 --check; $Q derive --qset k13 --step 300 --check; $Q derive --qset n0526 --step 1000
    scripts/scale_lookup/quota_gpu.sh null           # rule-A statistics of quota 128 (shared lock)
    scripts/scale_lookup/quota_gpu.sh shared1; scripts/scale_lookup/quota_gpu.sh shared2; scripts/scale_lookup/quota_gpu.sh exclusive
    scripts/scale_lookup/quota_gpu.sh diag-shared; scripts/scale_lookup/quota_gpu.sh diag-exclusive
    $Q table                                         # table 15.1 (quota/eval.json, quota/table_answers.md)
    scripts/jetson/chain_ws.sh export3 chain_export.py --sets b6_k13q,b6_n0526q
    scripts/jetson/acc8_ws.sh q_n0526_own q_n0526_100 q_n0526_300 q_n0526_1000 q_k13_own q_k13_100 q_k13_300
    WORK_ROOT=<main checkout>/data/work uv run python scripts/jetson/chain_compare.py --quota    # table 15.2
