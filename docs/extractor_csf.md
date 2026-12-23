# Cloth simulation filter as the ground step of the object extractor (ablation, 2026-11-19)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "csf". The user's instruction: "Ablate it, not apply it." The default extractor does not change. The cloth
simulation filter (CSF; Zhang et al. 2016, "An easy-to-use airborne LiDAR data filtering method based on cloth
simulation"; library [jianboqi/CSF](https://github.com/jianboqi/CSF), PyPI `cloth-simulation-filter` 1.1.7) is an
option of the processor extractor, off by default. Run ids `csf-*`; outputs `data/work/demos/csf/`.

Definitions: found = answered within 2 m and 5 deg of the truth; near = other answers within 15 m; wrong place =
answers more than 15 m from the truth; no ICP. Repeatability = share of the query objects with a map object within
0.8 m at the true pose (median over the 414 in-map validation queries; [map_oracle.py](../scripts/study/map_oracle.py)
definition, [scale_map.md](scale_map.md) section 1). Ground truth is read by the evaluation scripts only.

## Summary

**The cloth filter changes the objects but does not raise the found counts, on flat ground or on slopes, and it
costs about 190 ms per scan on one processor thread against 10 ms for the 3 x 3 minimum.** All numbers measured.

| Data, query part | Count | Stored ground step | Cloth, base (realtime_trees values) | Cloth, library defaults | Cloth, 0.5 m |
|---|---|---|---|---|---|
| Glen Shields validation, objects | repeatability / matched objects (median) | 61.5% / 107 | 63.1% / 101 | 64.0% / 93.5 | 63.8% / 106 |
| Glen Shields validation, triples `ours_gpu_tri_comb` | found of 414 | **391** | 382 | 375 | 391 |
| Glen Shields validation, quads `ours_gpu_quad_comb` | found of 414 | **375** | 369 | 371 (2 near) | 376 |
| DigiForests M1 (tune, line frozen there) | found of 190 | 176 | 177 | | |
| DigiForests D2 across sessions (report) | found of 591 | **282** | 235 | | |
| DigiForests D2 inside sessions (report) | found of 521 | **236** | 204 | | |

- No row answers at a wrong place (Glen Shields: more than 15 m; forest, frozen line: more than 5 m or 10 deg) and no
  row answers a Glen Shields not-in-map query. The forest cloth rows have fewer answers outside the 1 m limit (6 against 10, 2
  against 4).
- **Objects.** The cloth gives 3-10% fewer objects per scan; except at 2 m resolution the share found again at the
  true pose rises by 1.6-2.5 points, but the number of matched objects falls in every variant. It removes far, high
  objects whose 3 x 3 window has no ground (the cell minimum is then the object's own lower edge) and low objects
  (the cloth lies 0.04-0.13 m above the cell minimum). The found counts follow the number of matched objects, not
  the share.
- **Flat ground.** Glen Shields is flat (road grade at most 4%), so the slope argument does not apply. The loss is in
  the snow session: the cloth follows the snow banks, the cell minimum stays on the road.
- **Slopes.** On the forest plots (relief 1-2 m within 40 m) the cloth lies 0.12-0.15 m above the cell minimum and
  keeps fewer trunk points; it finds fewer on the report plot (-47 and -32), also with every top group answered.
- **Parameters.** Base = realtime_trees values (library defaults with slope smoothing off). Grid on Glen Shields
  validation (resolution 0.5 / 2 m, rigidness 1 / 2, smoothing, split at 0.5 m, library defaults): the finest cloth
  (0.5 m) is the only row level with the stored ground step end to end, at 1.4 s per scan.
- **Not run:** the Glen Shields test split (no gain on validation), the freeway, a GPU port of the cloth.

## 1. The option in the code

[objects.py](../src/ellipse_recog/landmarks/objects.py), `Objects(ground="csf", csf={...})`:

- The ground step of the default extractor: lowest z per 2 m cell, minimum over the 3 x 3 cells, height above that
  minimum (`height_above_ground`). With `ground = "csf"` the height above ground is the height above the cloth of the
  filter (`height_above_cloth`). The range filter before and every step after (height filter 0.3-6 m, voxels,
  clustering, cluster filters, features) do not change.
- The filter runs on the range-filtered points of the scan (2.5-100 m), voxel-downsampled to a quarter of the cloth
  resolution (as realtime_trees). The library returns the cloth as a regular grid; the height of every point is the
  bilinear interpolation of that grid, by the rule of the library's own ground / non-ground split (`c2cdist`). A
  test checks that this interpolation gives the library's split ([test_objects_csf.py](../tests/test_objects_csf.py)).
- `class_threshold` (off by default): the library's split first, points within this distance of the cloth are ground
  and are removed before the unchanged height filter. Together with the height filter of 0.3 m it acts as a lower
  height limit of max(threshold, 0.3 m).
- The parameters are stored in the extractor configuration only when the option is set, so the object cache key of
  the default extractor is the stored one (`objects-ec9a8b6d43`, tested). Every cloth variant has its own cache key,
  its own map folder and its own engine caches; no stored file is written.
- The GPU extractor ([objects_gpu.py](../src/ellipse_recog/landmarks/objects_gpu.py)) does not have the option. The
  combined variants read the processor extractor's cache (`live_extraction = false`), so the ablation needs no GPU
  code.
- The library's progress output (`std::cout`) goes to /dev/null during the call.

## 2. How the filter treats a scan of a rotating LiDAR

The filter was made for airborne point clouds: dense, nearly uniform ground cover seen from above. A single scan of
a rotating LiDAR on a car differs in four ways. What the library does in each case (read from its source,
`Rasterization.cpp`, `Cloth.cpp`, `c2cdist.cpp`):

1. **Collision height per cloth particle.** The cloud is turned upside down and the cloth falls onto it. Every cloth
   particle stops at the height of the input point nearest to it (in x, y) inside its cell, not at the lowest point
   of the cell. Where that point is on an object, the particle does not stop at the ground; it is held by the
   stiffness of the cloth (rigidness) to its neighbours that stopped on the ground.
2. **Empty disc under the sensor** (no ground returns within about 4-5 m on flat ground, estimated from the lowest
   beam at -25 deg and a mount about 2 m high; the extractor also drops points
   within 2.5 m). Particles in cells without a point take the height of the first particle with a point along their
   cloth row (first +x, then -x), else along their column, else the nearest by a breadth-first search (the
   library's "scanline" fill). In the disc this is the ground at the edge of the disc. Nothing in the disc is
   evaluated.
3. **Sparse far rings.** Beyond about 40 m the ground returns of neighbouring rings are several metres apart; cloth
   cells between rings get their height by the same scanline fill. The fill takes the next point along the cloth
   row, which can be an object or a wall. A cell filled from an object point lets its particle rise further (it is
   held by its neighbours only); a cell filled from a low point stops it low.
4. **Occlusion shadows** behind cars, walls and trunks have no ground points at all; the same fill applies. Inside
   large building footprints (facades seen, no ground) the cloth is held only by the stiffness at the edges.

What I did about it: nothing beyond realtime_trees' recipe (voxel input at a quarter of the resolution, cloth
interpolated at every point). The ablation tests the filter as it is designed, with its defaults; the grid in
section 3 tests the resolution (cells between far rings) and the rigidness (how far the cloth can rise where it is
not stopped). A fifth point matters for the method: **the library's parallel cloth step is not deterministic.** It
updates both particles of a constraint from several OpenMP threads at once; one scan run with 1 and with 4 threads
gave clouds that differ by up to 0.35 m (63% of the particles differ, 99th percentile 0.15 m). All object sets of
this work were extracted with one thread per process (deterministic; repeated runs gave identical clouds).

## 3. Parameters and how they were chosen

**Start values.** Library defaults (1.1.7, read from the installed module): cloth resolution 1 m, rigidness 3, time
step 0.65, 500 iterations, class threshold 0.5 m, slope smoothing on. ori-drs/realtime_trees (public code, read on
2026-11-19): `terrain.fit_terrain` sets only slope smoothing off and the cloth resolution (1 m in the ROS node,
`terrain.cell_size: 1`; 2 m in the offline notebook), voxel-downsamples its input to a quarter of the resolution, uses
the exported cloth as the terrain (linear interpolation, `RegularGridInterpolator`) and no ground / non-ground split;
everything else stays at the library defaults. Its input is a local map cropped to 20 m around the sensor, not one
scan. The base variant `csf_base` is these values: resolution 1 m, rigidness 3, slope smoothing off, no split.

**Grid** (Glen Shields validation only; one value changed at a time from the base; [csf.toml](../configs/boreas/csf.toml)
`[variants.*]`): resolution 0.5 and 2 m; rigidness 1 and 2 (the paper's values for steep slopes and relief); slope
smoothing on; the library's split at 0.5 m; and the library defaults together (`csf_lib`: smoothing on, split 0.5 m).
Time step and iterations stay at the defaults (the cloth stops earlier when it no longer moves).

**Rule** (fixed after the base had run end to end, before the repeatability of any other variant was read): the base runs end to
end; another cloth variant runs end to end (a) if it has the highest median repeatability of the cloth variants and
beats the base by at least 0.5 points, or (b) if its median number of matched query objects reaches the stored ground
step's (107). Rule (b) was added because the base raised the share and lowered the matched count, and lost end to end.

Result: rule (a) takes `csf_lib` (64.0% against 63.1% for the base); no cloth variant reaches 107 matched objects
(rule b; resolution 0.5 m comes closest with 106). End to end ran: the base, `csf_lib`, and resolution 0.5 m for
information (outside the rule, because it is the only variant near the stored matched count). The object table is
in section 5.

## 4. Time per scan

Processor, one process; ground step = the height of every range-filtered point (2.5-100 m, about 210,000 points); the
whole extraction = `Objects.extract`. Frames: 20 Glen Shields validation queries per set (A, B, B2, C, D, E, evenly
spaced: the frames of [extract_bench.py](../scripts/bench/extract_bench.py) `--limit 20`), 10 per set for 0.5 m. The
machine was not idle: load average 13-20 on 16 cores (other agents). Stage `time` of
[csf_ground.py](../scripts/study/csf_ground.py); `data/work/demos/csf/time_*.json`.

| Ground step | Threads | Ground step, ms median / p90 / max | Whole extraction, ms median / p90 / max |
|---|---|---|---|
| 3 x 3 cell minimum (stored) | 1 | 10.0 / 15.0 / 23.8 | 309 / 434 / 551 |
| cloth, base (1 m) | 1 | 189 / 297 / 432 | 481 / 639 / 764 |
| cloth, base (1 m) | 4 (not deterministic) | 103 / 149 / 189 | 426 / 571 / 730 |
| cloth, 0.5 m | 1 | 1,414 / 1,975 / 2,993 | 1,640 / 2,225 / 4,257 |
| cloth, 0.5 m | 4 (not deterministic) | 475 / 728 / 1,581 | 804 / 1,006 / 1,484 |

All measured under load. For scale (stored bench on the idle machine, `data/work/bench/extract/idle/summary.md`,
not measured by me): the processor ground step 10.1 ms, the GPU ground step 0.063 ms and the whole GPU extraction
0.70 ms per scan. The cloth at 1 m on one thread costs about 19 times the processor ground step, about 3,000 times
the GPU ground step, and about 100 times the whole kernel pipeline from scan to pose on Glen Shields (triples, 1.8
ms median, [scale_plan.md](scale_plan.md) section 10.2). A GPU port of the cloth was not attempted (the ablation
shows no gain).

DigiForests scans (levelled, 2.5-40 m, about 104,000 points; 34 scans of M1 and D2; one thread; load average 17-19):
cell minimum 7.3 ms, cloth 47.6 ms median (p90 8.2 and 62.6 ms). The cloth is smaller at 40 m range.

## 5. Object level, Glen Shields validation

Map: the landmark map of each variant from its own objects of the 2,237 outbound keyframes (merge as `ours`: 0.6 m,
seen in at least 2 keyframes). Queries: the 414 in-map validation queries (A, B, B2, C, D). Repeatability = median
over the queries of the share of query objects with a map object within 0.8 m (3D) at the true pose; pooled = all
matched objects over all objects; matched = median count; chance = the same share at the true pose moved 10 m
forward. Stage `objects` of [csf_ground.py](../scripts/study/csf_ground.py); table
`data/work/demos/csf/objects_table.csv`, per query `data/work/demos/csf/<variant>/queries.csv`.

| Variant | Changed from the base | Map objects | Query objects (median) | Extent, m (median) | Repeatability | Pooled | Matched (median) | Chance |
|---|---|---|---|---|---|---|---|---|
| stored ground step | (3 x 3 cell minimum) | 68,699 | 187 | 1.59 | **61.5%** | 60.0% | **107** | 7.6% |
| `csf_base` | (resolution 1 m, rigidness 3, smoothing off, no split) | 65,217 | 178 | 1.56 | 63.1% | 61.3% | 101 | 7.6% |
| `csf_lib` | smoothing on, split 0.5 m (library defaults) | 63,133 | 173 | 1.56 | **64.0%** | 61.5% | 93.5 | 6.8% |
| `csf_r05` | resolution 0.5 m | 66,298 | 181 | 1.56 | 63.8% | 61.9% | 106 | 7.4% |
| `csf_r2` | resolution 2 m | 62,916 | 168 | 1.55 | 60.7% | 58.9% | 93 | 7.5% |
| `csf_rig1` | rigidness 1 | 65,620 | 180 | 1.56 | 63.3% | 61.8% | 103.5 | 7.7% |
| `csf_rig2` | rigidness 2 | 65,272 | 179 | 1.55 | 63.6% | 61.5% | 101.5 | 7.7% |
| `csf_smooth` | smoothing on | 64,908 | 177 | 1.56 | 63.9% | 61.7% | 99.5 | 7.2% |
| `csf_t05` | split at 0.5 m | 63,451 | 175.5 | 1.57 | 63.2% | 61.4% | 97 | 7.0% |

All measured. The driver gives the stored map for the stored ground step (68,699 objects, positions equal to
`maps/outbound/ours-681279b46ff1/landmarks.npz`) and the stored repeatability (61% in
[scale_submap.md](scale_submap.md); 61.5% here). Per set, stored / base: A 68.1 / 70.4%, B 75.3 / 76.3%, B2 71.4 /
72.2%, C 58.3 / 60.8%, D 58.9 / 61.0%.

Reading:

- **Every cloth variant except 2 m gives fewer objects with a higher share found again** (+1.6 to +2.5 points), at the
  same chance level. **The number of matched objects falls** in every variant (93-106 against 107). The triples and
  quads need matched objects, not a share; section 6 follows the matched count, not the share.
- **What the cloth removes** (base against stored, query objects matched one-to-one within 0.3 m; 79% of the stored
  objects have a cloth counterpart, 81% the reverse):
  - far, high objects: objects 3-10 m above the sensor, median range 80 m, of which only 43% survive. In their 3 x 3
    window there is no ground return (occlusion, sparse far rings), so the cell minimum is the object's own lower
    edge and the object passes the 6 m limit. The cloth puts the ground there 3.9 m lower (median, 157 objects of 15
    scans) and 81% of these objects go over 6 m. At 60-100 m range the cloth puts 22% of the points above 6 m, the
    cell minimum 12% (30 scans).
  - low objects: the cloth lies 0.04-0.13 m above the cell minimum (median per range band, 30 scans; the cell
    minimum takes the lowest return of a 6 m window), so low parts drop under the 0.3 m limit: 249 of the 1,262
    stored objects below the sensor height have no cloth counterpart, and their points lie 0.27 m above the cloth
    against 0.49 m above the cell minimum (medians, 15 scans).
- Glen Shields is flat along the route: the road grade over 20 m is 0.8% at the median and at most 4.0% (map
  keyframe poses). The 3 x 3 minimum of 2 m cells passes ground into the height filter only above about 7.5% (0.3 m
  over the 4 m from the window edge to the far side of the centre cell). A slope effect is not expected here.
- Finer cloth (0.5 m) keeps the most objects and comes closest to the stored matched count; coarser cloth (2 m) and
  the split lose the most. Rigidness and slope smoothing change little.

## 6. End to end, Glen Shields validation

Map split `outbound` (Glen Shields outbound keyframes, 2,237 scans), `--split validation`, sets A, B, B2, C, D (414 in
map) and E (109 not in map); no ICP. The methods are the combined variants `ours_gpu_tri_comb` and
`ours_gpu_quad_comb` with unchanged values; the cloth rows differ only in `landmark_params.ground` and
`landmark_params.csf` ([csf.toml](../configs/boreas/csf.toml)), so map objects, map triples and quads, stop lists,
chance table and query objects are all rebuilt from the cloth objects. Driver
[run_csf_e2e.sh](../scripts/study/run_csf_e2e.sh); counts from the run files with `csf_ground.py runs`
(`data/work/demos/csf/runs_val.csv`).

**Check of the driver.** Run `csf-val-default` (the stored ground step through the same config and driver) gives the
stored runs query by query: 523 of 523 statuses equal for both methods, poses equal (triples 0, quads 6e-14 m largest
difference) against `scale-k-gs-validation-tri_comb-nr` and `scale-q-gs-val-comb`.

| Run | Ground step | Map objects | Triples found (of 414) | gained / lost | Quads found (of 414) | gained / lost | Near | Wrong place | E answered (of 109) |
|---|---|---|---|---|---|---|---|---|---|
| `csf-val-default` | stored (3 x 3 minimum) | 68,699 | **391** (A 68, B 21, B2 21, C 207, D 74) | | **375** (67, 21, 21, 195, 71) | | 0 | 0 | 0 |
| `csf-val-base` | cloth, realtime_trees values | 65,217 | 382 (68, 21, 21, 196, 76) | 8 / 17 | 369 (69, 21, 21, 191, 67) | 7 / 13 | 0 | 0 | 0 |
| `csf-val-lib` | cloth, library defaults | 63,133 | 375 (68, 21, 21, 192, 73) | 7 / 23 | 371 (69, 21, 21, 190, 70) | 11 / 15 | 2 (quads: C 2.04 m, D 2.62 m) | 0 | 0 |
| `csf-val-r05` (for information) | cloth, resolution 0.5 m | 66,298 | 391 (69, 21, 21, 201, 79) | 9 / 9 | 376 (68, 21, 21, 197, 69) | 9 / 8 | 0 | 0 | 0 |

All measured. Gained / lost: in-map queries found by the cloth row and not by the stored ground step, and the
reverse. Near and wrong place count all 523 queries of both methods.

Found per condition of the query sequence (A, B2: 5 days later; B: same session; C, D: four condition sequences;
`data/work/demos/csf/val_by_condition.csv`):

| Condition (queries) | Triples: stored / base / library / 0.5 m | Quads: stored / base / library / 0.5 m |
|---|---|---|
| same session (21) | 21 / 21 / 21 / 21 | 21 / 21 / 21 / 21 |
| 5 days later (90) | 89 / 89 / 89 / 90 | 88 / 90 / 90 / 89 |
| rain (88) | 87 / 88 / 88 / 88 | 87 / 86 / 86 / 87 |
| night (76) | 71 / 69 / 70 / 72 | 66 / 65 / 66 / 67 |
| summer (59) | 51 / 50 / 46 / 51 | 46 / 46 / 48 / 48 |
| **snow (80)** | **72 / 65 / 61 / 69** | **67 / 61 / 60 / 64** |
| all (414) | 391 / 382 / 375 / 391 | 375 / 369 / 371 / 376 |

Reading:

- **No cloth row finds more.** The rows the rule selects lose 9-16 triples and 4-6 quads; the finest cloth (0.5 m,
  outside the rule) is level (391 / 391, 376 / 375) with the same number of queries gained as lost. No row gives a
  wrong place or answers a not-in-map query; `csf_lib` gives 2 near quad answers (2.04 m, 2.62 m).
- **The order of the rows follows the matched count of section 5** (107 stored, 106 at 0.5 m, 101 base, 93.5
  library), not the share found again.
- **The loss is in the snow sequence** (map: November 2020 without snow; query: January 2021 with snow banks): -7
  and -11 triples with the base and library rows, -3 even at 0.5 m. The cloth follows the snow surface beside the
  road, the 3 x 3 minimum stays on the ploughed road in both sessions; with the cloth the lower parts of objects in
  the snow banks fall under the 0.3 m limit in the query and not in the map. This is a reading of the counts, not a
  separate measurement.
- The test split was not run: there is no gain on validation (task item 6).

## 7. Sloped terrain: DigiForests

The forest set with a working evaluation that uses this extractor is DigiForests (item D2 of
[demo_status.md](demo_status.md)): the front-end [digiforests.py](../scripts/forest/digiforests.py) levels each scan
from its own ground and then runs `landmarks/objects.py` with the frozen values "trunks" of
[d2.toml](../configs/forest/d2.toml). The filter therefore needs no new code there: a new extractor variant
`trunks_csf` (the same values, `ground = "csf"`, base cloth values) in `d2.toml`. The levelling and the second
levelling from thin vertical clusters (`axis_level`, which also calls `height_above_ground`) do not change. Wild-Places
(item D3) uses the tree observations of TreeLoc++, not this extractor, so the filter does not apply there.

Standard evaluation: [run_d2_gravity.sh](../scripts/forest/run_d2_gravity.sh) (4-DoF fit, every top group answered)
and the line frozen on M1, count >= 6.5 + 0.5 N ([d2_apply_frozen.py](../scripts/forest/d2_apply_frozen.py)); driver
[run_csf_forest.sh](../scripts/study/run_csf_forest.sh), without the debug files. The forest limits of D2 apply: found
= in-map query (a map scan within 5 m) answered within 1 m and 5 deg in 3D; wrong = any answer outside that limit.
Results `data/work/demos/forest/results/csf-d2g_*`, table `data/work/demos/csf/forest_d2.csv`.

Terrain (measured, every 40th scan, points 2.5-40 m after levelling): the cloth ground spans 1.1 m (M1) and 2.1 m
(D2) between its 5th and 95th percentile; the cloth lies 0.15 m (M1) and 0.12 m (D2) above the 3 x 3 minimum at the
median (5th percentile 0.28 and 0.50 m). The trunk band (0.5-3 m above ground) holds 31% / 34% of the points with the
cell minimum and 23% / 27% with the cloth.

| Plot, part (queries, in map) | Ground step | Objects per scan (median) | Repeatability (mean, in map) | Found (frozen line) | Wrong in map / all | Not-in-map answered | Found, every top group answered |
|---|---|---|---|---|---|---|---|
| M1, tune (330, 190) | stored, rerun | 69 | 85.3% | 176 | 0 / 0 | 112 | 188 |
| M1, tune | cloth | 59 | 92.2% | 177 | 0 / 1 | 118 | 189 |
| D2 across sessions, report (706, 591) | stored, rerun | 25 | 77.8% | 282 | 8 / 10 | 25 | 489 |
| D2 across sessions | cloth | 20 | 80.6% | 235 | 5 / 6 | 26 | 458 |
| D2 inside sessions, report (962, 521) | stored, rerun | 27 | 77.9% | 236 | 2 / 4 | 93 | 478 |
| D2 inside sessions | cloth | 22 | 79.6% | 204 | 2 / 2 | 69 | 441 |

All measured. The reruns of the stored ground step through the same driver give the stored counts exactly (M1 176,
D2 282 and 236; `d2g_*_trunks_frozen`). No answer of any row is at a wrong place (more than 5 m or 10 deg). Chance
level (mean share at random poses): M1 3.0% / 3.2%, D2 1.5% / 1.6%.

Reading: the same pattern as on Glen Shields. The cloth gives 15-20% fewer objects with a higher repeatability
(+1.7 to +6.9 points) and finds fewer on the report plot: across sessions 235 against 282 (-47), inside sessions 204 against
236 (-32), also without the line (458 against 489, 441 against 478). On M1, where the line was frozen, it is level
(177 against 176). Fewer answers come with fewer wrong ones (6 against 10, 2 against 4). The frozen line was set on
the objects of the cell minimum; with every top group answered the loss on D2 remains, so the line is not the cause.

## 8. Not done, caveats

Not done:

- Glen Shields test split (task item 6 needs a gain on validation; there is none). No freeway run.
- No GPU version of the cloth; no other ground filter (e.g. a lowest-point-per-column input to the cloth, or a
  ground plane per sector).
- The steps after the ground step were not adapted to the cloth (task rule). Two of them interact with it: the 6 m
  upper limit (it removes the far high objects that the cell minimum keeps) and the 0.3 m lower limit (the cloth
  lies 0.04-0.15 m higher than the cell minimum). A cloth row with other height limits would be a change of the
  extractor, not this ablation; not run.
- Rigidness and resolution were varied one at a time from the base, not jointly; time step and iterations not varied.

Caveats:

- **Same data for choice and report on Glen Shields.** The grid and the end-to-end rows are all on validation; the
  rule for the end-to-end rows was fixed after the base had run end to end (rule b was added because of it). The
  0.5 m row ran end to end outside the rule. Since no row gains, nothing was frozen from this choice.
- **The forest line was frozen on the stored ground step's objects (M1).** The cloth objects get the same line; with
  every top group answered the loss on plot D2 remains (458 against 489, 441 against 478), so the line is not the
  only cause. The forest uses its own limits (1 m and 5 deg in 3D, in map = a map scan within 5 m).
- **Times are under load** (load average 13-20 on 16 cores from other agents); the GPU comparison numbers are the
  stored idle bench, not mine. The extraction times stored in the cloth caches (`extract_s`) were taken with four
  worker processes on the loaded machine and are not reported.
- **Thread count.** The library's parallel cloth step is not deterministic (section 2); all objects were made with
  one thread. The 4-thread times in section 4 are for a cloth that differs from the one-thread cloth.
- **The cloth input** is the voxel centroids at a quarter of the resolution (realtime_trees). The library stops each
  particle at the point nearest to it in its cell, not the lowest; in vegetation and snow this lifts the cloth.
- The snow reading in section 6 (cloth on the snow banks) is an interpretation of the per-condition counts and of the
  offset measurement, not a measurement on the snow scans themselves.

## Reproduction

```bash
env -u PYTHONPATH uv sync --all-extras                     # cloth-simulation-filter is in the extra "lidar"
# object level: cache, landmark map and numbers per variant (configs/boreas/csf.toml [variants.*]), then the table
scripts/study/run_csf.sh csf_base csf_lib csf_r05 csf_r2 csf_rig1 csf_rig2 csf_smooth csf_t05
env -u PYTHONPATH uv run python scripts/study/csf_ground.py objects --variant grid     # stored ground step
# time per scan (120 validation frames), one and four threads
OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/study/csf_ground.py time --variant csf_base
OMP_NUM_THREADS=4 env -u PYTHONPATH uv run python scripts/study/csf_ground.py time --variant csf_base
OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/study/csf_ground.py time --variant csf_r05 --per-set 10
OMP_NUM_THREADS=4 env -u PYTHONPATH uv run python scripts/study/csf_ground.py time --variant csf_r05 --per-set 10
# end to end (Glen Shields validation, no ICP)
scripts/study/run_csf_e2e.sh csf-val-default validation ours_gpu_tri_comb ours_gpu_quad_comb
scripts/study/run_csf_e2e.sh csf-val-base validation csf_tri_base csf_quad_base
scripts/study/run_csf_e2e.sh csf-val-lib validation csf_tri_lib csf_quad_lib
scripts/study/run_csf_e2e.sh csf-val-r05 validation csf_tri_r05 csf_quad_r05
env -u PYTHONPATH uv run python scripts/study/csf_ground.py runs --runs csf-val-default csf-val-base csf-val-lib \
    csf-val-r05 --tag val --pairs csf-val-default:ours_gpu_tri_comb=csf-val-base:csf_tri_base ...
# DigiForests
OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py extract --plot m1 --variant trunks_csf
OMP_NUM_THREADS=1 env -u PYTHONPATH uv run python scripts/forest/d2_digiforests.py extract --plot d2 --variant trunks_csf
scripts/study/run_csf_forest.sh trunks trunks_csf
env -u PYTHONPATH uv run python scripts/study/csf_ground.py forest --tag d2 --names csf-d2g_m1_trunks_frozen ...
```

Files: [csf_ground.py](../scripts/study/csf_ground.py) (stages extract, objects, time, table, runs, forest),
[run_csf.sh](../scripts/study/run_csf.sh), [run_csf_e2e.sh](../scripts/study/run_csf_e2e.sh),
[run_csf_forest.sh](../scripts/study/run_csf_forest.sh), [csf.toml](../configs/boreas/csf.toml), variant
`trunks_csf` in [d2.toml](../configs/forest/d2.toml), test [test_objects_csf.py](../tests/test_objects_csf.py).
New data: object caches `data/work/landmarks/objects-<hash>` (one per cloth variant, marker `csf_owner.json`), maps
`data/work/maps/outbound/ours-b348a45f5e83` (base), `ours-6dd983b4ab6e` (library defaults) and `ours-55ecafbd267e`
(0.5 m) with their engine
caches and chance tables, runs `data/work/runs/csf-*`, forest objects `data/work/demos/forest/d2/*_trunks_csf.npz`
and results `data/work/demos/forest/results/csf-d2g_*`, tables and logs in `data/work/demos/csf/`.
