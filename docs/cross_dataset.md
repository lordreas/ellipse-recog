# One joint map of several datasets (cross-dataset localisation, first step)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "cross", 2026-11-20. The user's target: one scan, and the method says in which dataset it is and where, or "not
in map". First meaning: one joint map of different places. Methods frozen: `v3_quat_nb_q` (upright-free quads) and
`ours_gpu_tri_comb` (triples), decision `decide_nfa` with the local term; no threshold changed. Definitions (user's
decision of 2026-11-18): found = answered within 2 m and 5 deg of the truth; near = other answers within 15 m; wrong
place = answers beyond 15 m; refused = no answer. No ICP. Every count below comes from the per-query result files
`data/work/runs/<run id>/results/<pack>/<method>.jsonl` (one JSON row per query: class `cls`, errors, the decision terms
and the stored groups); the tables are written by `scripts/cross/report.py` into `data/work/demos/cross/tables/`.
All numbers are measured unless marked "estimated". Times were measured while other agents ran (load average 15-25 on
16 threads, several GPU jobs at once): they are marked "under load"; section 8 has the commands for the idle machine.

## Answer

- **Built:** one joint map of the five LiDAR datasets on disk, one extractor with one set of values (today's objects,
  frozen Boreas values): Boreas Glen Shields and freeway (one part in their common frame), Oxford Spires Christ Church,
  Wild-Places Venman (WildScenes submaps) and DigiForests D2 (both extracted here with the common values). 65.3 km,
  741,642 objects; GPU map 320 MB (quads, 4.9 MB per km) and 432 MB (triples, 6.6 MB per km). No dataset label reaches
  the method; the dataset of an answer follows from its position. On their own maps both methods reproduce the stored
  runs exactly (same class in all 523 + 4,442 + 16,647 + 252 queries).
- **Joint map, quads / triples, found own -> joint** (reference map `all5bu`): Glen Shields validation 378 -> 363 /
  391 -> 362, test 3,739 -> 3,625 / 3,817 -> 3,769; freeway 7,696 -> 11,649 / 8,355 -> 12,641 (the 5,178 Glen Shields
  frames of the freeway set FN are now found through the Glen Shields map); Christ Church 27 -> 22 / 4 -> 0; Venman
  511 -> 502 / 436 -> 421; D2 658 -> 639 / 648 -> 649. **One answer in another dataset** (a Christ Church hall query
  answered in Venman); no town or freeway query is answered in a forest.
- **Why the losses:** the forests at the common values are dense (190-330 objects per scan); at wrong poses they match
  many query objects by chance, so the ratio rule (top count 3 x the best group more than 5 m away) refuses, and their
  groups take the 8 vote groups. Without them (or with the forests at their own sparse values) Glen Shields loses only
  7 / 35-39 queries (validation / test, quads). The bound itself refuses few (34 of 1,066 lost queries).
- **Two builder findings:** (1) Glen Shields and the freeway share the Boreas frame and road; placed apart they make
  one place appear twice and the ratio rule refuses (validation 378 -> 246). (2) The engine's stop list over the
  joint map removes 54% of Venman's quads (10% in its own map); the joint map keeps every dataset's own stop list
  (union of the own caches).
- **Leave one dataset out:** 1 false answer in 2 x 23,670 queries (the same Christ Church query, in Venman). Glen
  Shields left out: 117 of 523 validation queries are still found through the freeway map (same frame), 0 false.
- **The decision and the map size:** p stays a local rate; H = max(candidate poses, map views) adds up over the
  datasets (views 2,237 -> 26,183 for Glen Shields: the bound 10^1.1 stricter), as designed. Not covered: places of
  different density (the ratio rule above).
- **500 km (distractor test, cost and chance answers only):** a map of 500.7 km (4.65 M objects, 103.6 M quads) was built (union of 24
  part caches, 8.3 GB of RAM) but **does not load under the 10 GB rule**: the run was killed at 10.9 GB after 25 s (the
  lookup grid is built from all descriptors at once). At 102 and 249 km: **no answer in a distractor copy**; found on a
  fixed sample of 2,060 queries 1,264 -> 1,216 -> 1,041 (quads; the ratio rule against mirrored copies), median
  candidates x2.5 at 249 km, the 4 M cap reached by 123 queries; GPU map 4.1-4.9 MB per km.
- **What breaks with the map size:** the float32 count (relative to the map centre: 17% of the counts change by 1-3 at
  250 km; not fixed), the 23-bit object index (8.4 M objects, about 770 km of freeway), the host memory of the map build
  and load (9.6 GB for the engine's build at 65 km; 28 MB per km at load), and the query cost (candidates x2.5 at
  249 km, the 4 M cap reached). Section 2.1, decisions in section 9.
- **Next datasets (proposal):** Boreas Road Trip routes (470 km of drives, CC BY 4.0, same sensor and frame), then
  VBR car sequences (Rome, 32.5 km, CC BY-SA 4.0); section 6.

## 1. Inventory (step A)

One extractor with one set of values for all datasets: today's `objects` (`landmarks/objects.py`) with the frozen
Boreas values (`max_footprint 4.0, min_extent_z 0.25, min_points 6, max_range 100`; minimum range 2.5 m, voxel 0.15,
height band 0.3-6 m), on a level cloud. Map = the map builder of Boreas (`landmarks.map.build_landmark_map`: keyframe
objects moved with the true pose, merged within 0.6 m, seen in at least 2 keyframes). Map length = the sum of the steps
between consecutive map keyframes; a step above 50 m (a jump between two parts of a route) is not counted.

| Map (dataset) | Extractor values | Landmarks from | Map scans | Landmarks per map scan (median) | Map objects | Map km | Objects per km | Queries, landmarks per query (median, p10-p90) |
|---|---|---|---|---|---|---|---|---|
| `gs` Boreas Glen Shields (outbound) | common | `data/work/landmarks/objects-ec9a8b6d43` (the reference methods' cache) | 2,237 | 182 | 68,699 | 4.51 | 15,200 | validation 523: 177 (82-288); test 4,442: 182 (104-284) |
| `fw` Boreas Road Trip freeway | common | the same cache | 22,003 | 166 | 626,189 | 57.36 | 10,900 | 16,647: 162 (101-246) |
| `cc` Oxford Spires Christ Church | common, IMU-levelled | `data/work/demos/extractors/spires/cache` (key `objects`) | 607 | 23 | 2,776 | 0.63 | 4,400 | 252: 32 (17-47) |
| `venman` Wild-Places Venman (WildScenes submaps) | common | `data/work/demos/cross/forest/venman_*_common.npz` (extracted here) | 1,080 | 189 | 30,853 | 2.42 | 12,700 | 1,100: 213 (118-272) |
| `d2` DigiForests D2 | common | `data/work/demos/cross/forest/d2_*_common.npz` (extracted here) | 256 | 321 | 13,125 | 0.35 | 37,500 | 706: 334 (280-383) |
| `venman_trunks` (labelled) | forest "trunks" | `data/work/demos/forest/d2/venman_*_trunks.npz` + `_level2.npz` | 1,080 | 32 | 4,877 | 2.42 | 2,000 | 1,100: 36 (13-62) |
| `d2_trunks` (labelled) | forest "trunks" | `data/work/demos/forest/d2/d2_*_trunks.npz` + `_level2.npz` | 256 | 35 | 1,071 | 0.35 | 3,100 | 706: 25 (16-33) |

"Common" = today's objects with the frozen Boreas values; "trunks" = min_height 0.5, max_height 3.0,
max_footprint 1.2, min_extent_z 1.0, min_points 8, max_range 40, voxel 0.1 (`configs/forest/d2.toml`). Table file:
`data/work/demos/cross/tables/inventory.md`; query packs `data/work/demos/cross/queries/<pack>.npz`. Licences: Boreas
CC BY 4.0, Oxford Spires CC BY-NC-SA 4.0, Wild-Places CC BY-NC-SA 4.0 (provider page); the licences of the WildScenes
clouds and of DigiForests were not checked again here.

- **Levelling.** Boreas: the vehicle LiDAR is level (as in every stored run). Christ Church: the IMU gravity of the
  hand-held unit (the set `obj1` of docs/spires_e2e.md; the answer is turned back to the scan frame). Forests: the
  levelling of the forest pipeline, from the scan only: ground plane, then the mean axis of thin vertical clusters
  (`scripts/forest/digiforests.py`; the cached rotations were recomputed on the first 3 scans of every session: same to
  0.0). Extraction with the common values on the ground-levelled cloud, then turned by the axis levelling, as the
  forest pipeline does (`scripts/cross/forest_extract.py`; 0.09-0.17 s per scan, one thread).
- **Forest values ("trunks", dataset-specific)** are kept as labelled rows (`venman_trunks`, `d2_trunks`): the forest
  pipeline's caches, the same levelling, the same map builder. They are not in any joint map.
- **Not on disk with the common values:** the Wild-Places tree observations of TreeLoc++ (`data/datasets/forest_other/`)
  are trees from another extractor; they are not used. Venman V-03, V-04 and Karawatha were not extracted (one query
  session per forest is enough for this step).
- **Query sets.** Glen Shields validation 523 (A 69, B 21, B2 21, C 217, D 86, E 109) and test 4,442 (A 382, B 318,
  B2 318, C 1,529, D 1,280, E 615); freeway 16,647 (FA 5,679, FB 588, FC 4,955, FE 247, FN 5,178; FN = Glen Shields
  frames); Christ Church 252 (hall 215, staircase 37); Venman V-02 against V-01: 1,100 submaps; D2 2023-10 (404) and
  2024-07 (302) against 2023-03. The forest query sets were chosen before the first run; nothing was tuned on any of
  them (the methods are frozen).

## 2. Joint map builder (step B)

Code: [cross/joint.py](../src/ellipse_recog/cross/joint.py), [cross/data.py](../src/ellipse_recog/cross/data.py),
driver [scripts/cross/cross.py](../scripts/cross/cross.py). The joint map is one ordinary `LandmarkMap` in one frame.
Each part (a dataset map, or a distractor copy) is turned about the vertical by its own yaw (fixed seed 20261120) and
moved to its own place (shelf packing of the x, y boxes, 5 km between boxes); object, keyframe and observation indices
are shifted, so every per-keyframe view, and so every map tuple, is the one of the part's own map. `placement.json`
holds yaw, offset, the transform G and the index ranges of every part. The method gets nothing else: a query is its
landmarks; no dataset label reaches it. The dataset of an answer follows from its position (nearest map keyframe,
evaluation only, `joint.Regions`).

**Two findings changed the builder.**

1. **Glen Shields and the freeway are not different places.** Both Boreas splits use one ENU frame (the 5,178 FN rows
   have the same x, y in both split tables), and 717 of the 2,237 Glen Shields map keyframes lie within 20 m of a
   freeway map keyframe (the road trip starts on the Glen Shields roads). Placed apart (map `all5`), that road is in
   the joint map twice, and the ratio rule refuses: Glen Shields validation 378 -> 246 found (quads), 391 -> 197 (triples), and the FN frames of the freeway are answered in the Glen Shields copy (4,280 and 4,410 "wrong places" that are the right place in the other copy; section 3.3). So datasets that share a frame form one part in their
   common frame (`data.COMBINED`: part `boreas` = Glen Shields + freeway; objects of both maps are kept, not merged).
   The other parts are disjoint places (Oxford, Brisbane, the DigiForests plot).
2. **A stop list over the joint map is not a per-dataset quantity.** The engine's rule (`map_select cap_random`, drop
   10% / 20% of all tuples, at most K per lookup cell) applied to the joint map takes K from the whole map. The forest
   maps with the common values crowd a few lookup cells, so the joint stop list removes far more of their tuples than
   their own one (`report.py stoplist`, `tables/stoplist_all5b.md`):

   | Method | Limit K per lookup cell: own GS / FW / CC / Venman / D2; joint | Share of the dataset's tuples removed, own map -> joint map: GS / FW / CC / Venman / D2 |
   |---|---|---|
   | `v3_quat_nb_q` (drop 10%) | 213 / 1,381 / 40 / 6,080 / 617; joint 2,499 | 0.10 -> 0.087 / 0.072 / 0.179 / **0.537** / **0.294** |
   | `ours_gpu_tri_comb` (drop 20%) | 271 / 3,547 / 27 / 2,594 / 386; joint 4,239 | 0.20 -> 0.144 / 0.196 / 0.214 / **0.371** / **0.246** |

   The reference joint map therefore keeps every part's own stop list: its engine caches
   are the union of the parts' own caches (`joint.union_caches`; map `all5bu`). The engine-rule variant (`all5b`) is
   reported as a row. The union also bounds the build memory (section 2.2).

### 2.1 Number formats on the path, and what breaks at which map size

| Item (code) | Format | Holds up to | At 500 km |
|---|---|---|---|
| Map object positions, lookup, candidate fits, pooled fits, final fit (`xm`, CUDA kernels) | float64 | resolution 1e-10 m at 500 km | holds |
| Quad pre-test of the lookup (`quad_pre`, `quad_hit`), triple test (`tri_hit_m`) | float32 of float64 differences to object A | relative to the tuple's own size; independent of the map extent | holds |
| **Match count** (pooled pose, final count, local term; `group_solve`, `group_solve3`, `q2_group_solve`, `v3` kernels, `shift_counts`, `cpu/engine.object_grid`) | **float32 positions relative to the map centre** (mean of all objects) | float32 spacing 2 mm at 30 km from the centre, 16 mm at 250 km, 31 mm at 500 km | degrades, see below |
| Object index in the pooled-pair keys and the count keys (`q << 23 \| m`, `d2q << 23 \| e`; asserted in `Backend`, `TripleBackend`) | 23 bits | 8,388,608 map objects | 4.65 M objects in the 500 km test map; the limit is reached at about 770 km of freeway (10,900 objects per km) or 550 km of town (15,200 per km) |
| Map tuple rows in the kernels (`(int)(c & 0xffffffff)`) | int32 | 2.1 G tuples | about 140 M quads, holds |
| `lookup_inplace.lexicographic` (row order recomputed instead of stored) | object indices below 2^21 | 2,097,152 objects | above it the original-row array is stored: 4 bytes per tuple more (correct, more memory) |
| Lookup cells | descriptor space | independent of the map extent | holds |
| Vote bins, upright-free quads (`vote3d.make_layout`) | x, y fields over the map box, 3 m | 12,600 km per axis without z (393 km with z bins, not used) | holds |
| Vote bins, triples (`tri_vote_bins`) | 22-bit x, y about the frame origin, 3 m; 12-bit z | +-6,291 km; z +-6.1 km | holds |
| Object grid of the count (`core.lookup.object_grid`) | dense cells unless above 50 M cells, then occupied cells only (int64 keys) | | holds |
| Chance table (`decision.chance_table`) | 40 m cells, `i << 32 \| j` from the map minimum | 171,000 km | holds |
| Stop list (`select_map_tuples`) | a share of the map's tuples, K per cell from the whole map | relative to the whole map, not to a dataset | see finding 2; the union keeps it per dataset |
| Candidate cap (4 M per query) | absolute; the candidates grow with the map | no query at the cap in the 65 km map (largest 3.6 M, freeway triples) | reached at 249 km (123 Venman queries, quads; section 5); the cap then drops candidates (correct, fewer found) |
| Number of vote groups (8 per query) | absolute | in the 65 km map the true group is missing from the 8 for 76 of the 141 lost Glen Shields quad queries (section 3.2) | more places, more rival groups: not a format limit, a design limit |
| Engine build on the host (`build_engine` over the whole map, then the stop list) | int64 tuples + float64 descriptors (80 bytes per quad, 64 per triple), all views at once | 9.6 GB of RAM for the 65 km joint map: the 10 GB process rule allows no larger map built this way | breaks; the union builder (one part at a time) needs 4.7 GB at 249 km |
| Engine cache loaded by the method (`engine_map`, `InplaceGrid`) | the whole cache in RAM, then converted | 7.0 GB at 249 km (quads; run `cross-scale-e250`) | breaks: the 500.7 km map (103.6 M quads) was killed at 10.9 GB of RAM during the load (run `cross-scale-e500`, exit 137 after 25 s): the cache in RAM (int32 tuples 1.7 GB, float64 descriptors 5.0 GB) plus the copies of `InplaceGrid` (gathered tuples, their int32 conversion, float32 descriptors for `HashGrid`) |

**The float32 count** (`scripts/cross/precision.py`): for every answered query of the own-map runs (every 2nd of Glen
Shields, every 8th of the freeway) the count at the answer pose was recomputed with the positions rounded as the kernels
round them when the map centre lies D away (D = 0 is the float64 count):

| Distance D of the map centre | 30 km | 125 km | 250 km | 500 km | 1,000 km |
|---|---|---|---|---|---|
| float32 spacing of a position | 2 mm | 8 mm | 16 mm | 31 mm | 63 mm |
| Glen Shields (2,059 answers): counts changed | 54 (2.6%), +-1 | 203 (9.9%), -2..+1 | 347 (16.9%), -2..+3 | 613 (29.8%), -3..+3 | 930 (45.2%), -4..+4 |
| Freeway (964 answers): counts changed | 16 (1.7%), +-1 | 75 (7.8%), -2..+3 | 134 (13.9%), -2..+3 | 258 (26.8%), -4..+3 | 401 (41.6%), -4..+3 |

Files: `data/work/demos/cross/tables/precision_gs.csv`, `precision_fw.csv` (one row per answer, count per D).

The counts change by 1 to 4 at the border of the 0.8 m radius; the changes have both signs. On the stored freeway map
(46 km long) the count already lives with D up to about 25 km (estimated from the map box). This is a plain defect of precision. It was **not fixed**:
the fix touches six kernels and the CPU engine (proposal: keep float32 and store each position as a high and a low
float32 part, or positions relative to a tile origin); it changes no answer of today's maps when off. Decision for
the lead (section 9).

**The decision and the map size.** `decide_nfa` has three map-size terms:

- the chance p is a per-40 m-cell rate measured on the map itself (map objects near the cell turned and shifted by
  3-20 m). The parts are more than 5 km apart, so a cell's neighbourhood holds only its own part: p is the same
  quantity in the joint map. Its values differ from the own map's only through the cell partition (yaw, offset) and the
  random draws (one generator over all cells in key order). Measured on the queries found on both maps
  (`report.py bound`, `tables/bound_all5bu.md`), p at the answer, joint / own, median (p10-p90): freeway 1.01
  (0.64-1.69), Christ Church 1.04, Venman 1.06 (0.69-1.32), D2 1.20, Glen Shields 1.22-1.43 (0.81-2.10). The rise on
  Glen Shields is not noise alone: where Glen Shields and the freeway overlap, both maps' objects are in the part, the
  map is denser there, and more of the turned and shifted objects land on an object. The spread of 0.64-2.1 on a single
  query comes from the other cells and draws (16 draws per cell; not separated from the density effect here).
- H = max(candidate poses that voted, number of map views): the views add up over the datasets (2,237 on Glen Shields,
  26,183 in the joint map, so +1.07 in log10 of the bound where the views dominate), and the candidate poses grow with
  the candidates. So the bound gets stricter as the map grows, as designed. Measured (same queries): log10 H joint /
  own, median: Glen Shields +1.05 to +1.14, D2 +1.10, Christ Church +2.05, Venman +0.23, freeway +0.11; the median
  bound of the found Glen Shields queries moves from 10^-50.5 to 10^-49.2 (quads, validation), far below the 10^-2 of
  the rule. So **the decision holds for a joint map as a relative quantity**: p stays a local rate, H counts the places
  of the whole map. What it does not do: compare places of different density (next item).
- the ratio rule (top count at least 3 times the best group more than 5 m away) compares raw counts between places;
  in a joint map the rival can lie in another dataset of another density (section 3.2).

### 2.2 Cost per km

Measured on the maps of this work (GPU map = allocated GPU memory after `load_map`, one method per process; host =
files and RAM; run manifests `data/work/runs/cross-*/manifest.json`, logs `data/work/demos/cross/logs/`):

| Map | km | Objects (per km) | Quads after the stop list | GPU map, quads (MB per km) | Triples after the stop list | GPU map, triples (MB per km) |
|---|---|---|---|---|---|---|
| Glen Shields own | 4.51 | 68,699 (15,200) | 1,707,960 | 56.2 (12.5) | 3,346,806 | 66.7 (14.8) |
| Freeway own | 57.36 | 626,189 (10,900) | 14,352,772 | 267.3 (4.66) | 27,501,606 | 357.5 (6.23) |
| Christ Church own | 0.63 | 2,776 (4,400) | 54,349 | 1.3 (2.1) | 116,514 | 2.8 (4.5) |
| Venman own (common values) | 2.42 | 30,853 (12,700) | 761,120 | 14.6 (6.0) | 1,481,682 | 20.0 (8.3) |
| D2 own (common values) | 0.35 | 13,125 (37,500) | 427,863 | 7.7 (21.9) | 900,603 | 12.4 (35.4) |
| Joint `all5bu` | 65.28 | 741,642 (11,400) | 17,304,064 | 320.5 (4.91) | 33,347,211 | 432.0 (6.62) |
| Distractor map `e100` | 102.17 | 1,101,335 (10,800) | 25,348,421 | 467.3 (4.57) | 48,628,632 | 630.2 (6.17) |
| Distractor map `e250` | 249.2 | 2,443,767 (9,800) | 55,429,653 | 1,012.5 (4.06) | | |
| Distractor map `e500` | 500.7 | 4,653,980 (9,300) | 103,610,413 | not loaded (host RAM, section 2.1) | | |

- **Per km of map** (freeway density, the bulk of a road map): GPU 4.7 MB (quads) and 6.2 MB (triples); host files
  1.25 MB for the landmark map, 20 MB (quads) and 31 MB (triples) for the engine caches as the engine writes them
  (int64 indices, float64 descriptors), 16 and 25 MB in the union caches (int32 indices).
- **Building**: the engine's own rule on a whole joint map (`build_engine`: all map tuples of all views, then the
  stop list over all of them) peaked at **9.6 GB of RAM for the 65 km joint map** (`prebuild-all5b.log`, both methods;
  41.7 M triples before the stop list, about 230 bytes per triple). Under the 10 GB rule per process no larger joint
  map can be built that way. The union builder needs one part at a time plus the result: 4.0 GB for `all5bu` (both
  methods), 3.4 GB for `e100` (quads), 4.7 GB for `e250` and 8.3 GB for `e500` (quads; the result arrays of 64
  bytes per quad dominate, so at about 600 km the union of the quads exceeds 10 GB as well, estimated).
- **Per query**: the lookup visits every map tuple in the probed descriptor cells, so the candidates grow with the map
  (Glen Shields validation, quads: median 17,000 on its own map, 211,000 in the 65 km joint map; section 3). The
  candidate cap (4 M) bounds the working memory, not the growth below it. The query cost does not stay constant as
  the map grows: section 5.

## 3. Runs (step C)

### 3.1 Own maps (identity) and the reference joint map `all5bu`

**Own maps reproduce the stored runs** (`report.py identity`): same class in every query: Glen Shields validation
523 of 523 (`v3_quat_nb_q` 378 found against `scale-v-gs-val-D2`, `ours_gpu_tri_comb` 391 against
`scale-k-gs-validation-tri_comb-nr`), test 4,442 of 4,442 (3,739; 3,817), freeway 16,647 of 16,647 (7,696; 8,355),
Christ Church 252 of 252 (27; 4); answer positions within 2.2e-11 m. Runs `cross-own-gs`, `-fw`, `-cc`; Glen
Shields validation repeated with the final code (warm-up change included): `cross-own-gs-final`, 523 of 523 for both
methods. The forests have no stored run (`cross-own-venman`, `-d2`, `-venman_trunks`, `-d2_trunks`).

**Own map -> joint map `all5bu`** (65.3 km; runs `cross-own-*`, `cross-joint-all5bu`; `tables/summary_own_all5bu.md`,
`tables/change_all5bu.md`, lost queries `tables/change_all5bu_lost.csv`). Wrong place: none on the own maps.
Candidates: median. Engine time: median, under load (own maps with one job at a time, the joint map with three to
four GPU jobs at once; the times are not comparable between the two columns). Working memory: largest.

| Pack | Method | Queries | Found own -> joint | Near joint | Wrong place joint (dataset) | Refused own -> joint | Candidates own -> joint | Engine ms own -> joint | Working MB own -> joint |
|---|---|---|---|---|---|---|---|---|---|
| GS validation | quads | 523 | 378 -> **363** | 0 | 0 | 145 -> 160 | 16,963 -> 211,131 | 2.5 -> 8.4 | 31 -> 64 |
| | triples | 523 | 391 -> **362** | 0 | 0 | 132 -> 161 | 30,332 -> 443,375 | 2.1 -> 26.2 | 10 -> 124 |
| GS test | quads | 4,442 | 3,739 -> **3,625** | 0 | 0 | 703 -> 817 | 10,121 -> 114,888 | 2.4 -> 6.0 | 31 -> 67 |
| | triples | 4,442 | 3,817 -> **3,769** | 0 | 0 | 625 -> 673 | 19,618 -> 247,516 | 1.8 -> 23.0 | 10 -> 153 |
| Freeway | quads | 16,647 | 7,696 -> **11,649** | 10 | 0 | 8,940 -> 4,988 | 92,849 -> 127,610 | 5.7 -> 6.9 | 32 -> 67 |
| | triples | 16,647 | 8,355 -> **12,641** | 1 | 0 | 8,290 -> 4,005 | 368,225 -> 399,633 | 9.9 -> 27.7 | 198 -> 244 |
| Christ Church | quads | 252 | 27 -> **22** | 0 | **1 (Venman)** | 225 -> 229 | 2,003 -> 230,572 | 1.6 -> 14.3 | 31 -> 43 |
| | triples | 252 | 4 -> **0** | 0 | 0 | 248 -> 252 | 7,069 -> 1,300,234 | 1.4 -> 40.6 | 4 -> 219 |
| Venman | quads | 1,100 | 511 -> **502** | 3 | **1 (Venman, 47 m, turned 177 deg)** | 589 -> 594 | 999,451 -> 1,647,132 | 30.6 -> 50.0 | 117 -> 174 |
| | triples | 1,100 | 436 -> **421** | 0 | 0 | 664 -> 679 | 359,827 -> 1,297,326 | 15.2 -> 54.8 | 63 -> 217 |
| D2 | quads | 706 | 658 -> **639** | 14 | 0 | 35 -> 53 | 14,578 -> 183,114 | 8.0 -> 14.1 | 31 -> 88 |
| | triples | 706 | 648 -> **649** | 3 | 0 | 56 -> 54 | 17,757 -> 388,584 | 2.4 -> 34.7 | 4 -> 101 |

Per query set, found own -> joint (quads; triples), from `tables/change_all5bu.md`:

| Set | Queries | Quads | Triples |
|---|---|---|---|
| GS validation A / B / B2 / C / D / E | 69 / 21 / 21 / 217 / 86 / 109 | 67->65 / 21->21 / 21->21 / 199->186 / 70->70 / 0->0 | 68->63 / 21->21 / 21->21 / 207->182 / 74->75 / 0->0 |
| GS test A / B / B2 / C / D / E | 382 / 318 / 318 / 1,529 / 1,280 / 615 | 382->382 / 318->318 / 315->313 / 1,487->1,427 / 1,237->1,185 / 0->0 | 382->382 / 318->318 / 318->318 / 1,522->1,489 / 1,277->1,262 / 0->0 |
| Freeway FA / FB / FC / FE / FN | 5,679 / 588 / 4,955 / 247 / 5,178 | 5,342->5,236 / 550->539 / 1,773->1,662 / 19->13 / 12->4,199 | 5,497->5,467 / 557->558 / 2,252->2,219 / 26->26 / 23->4,371 |
| Christ Church hall / staircase | 215 / 37 | 27->22 / 0->0 | 1->0 / 3->0 |
| Venman V-02 | 1,100 | 511->502 | 436->421 |
| D2 2023-10 / 2024-07 | 404 / 302 | 378->376 / 280->263 | 384->385 / 264->264 |

- **Freeway +3,953 / +4,286:** the FN set (5,178 Glen Shields frames) is now found through the Glen Shields map of the
  same part (FN 12 -> 4,199 quads, 23 -> 4,371 triples). The other freeway sets lose: FA 5,342 -> 5,236, FB 550 -> 539,
  FC 1,773 -> 1,662, FE 19 -> 13 (quads); FA 5,497 -> 5,467, FC 2,252 -> 2,219 (triples).
- **Glen Shields** loses in sets C and D (the part of the route the freeway map also covers, and the end of it):
  quads C 1,487 -> 1,427, D 1,237 -> 1,185 (test); the not-in-map set E stays at 0 answers in every run.
- **Answers in another dataset: 1** (a Christ Church hall query, 40 objects, answered in Venman with 21 matched, rival
  7, bound 10^-2.1). One Venman answer is wrong inside Venman. No town or freeway query is answered in a forest.

### 3.2 Why queries are lost (rule that refused them)

`report.py change` takes the decision terms that every result row stores (top count, best group more than 5 m away,
log10 bound with and without the local term, H, p, the first 8 groups and their positions) and names the rule:

| Pack | Method | Lost / gained | Refused by: ratio only / bound (global term) / bound (local term) / ratio and bound / answered elsewhere | Dataset of the rival group (best group more than 5 m away) | True group among the 8 groups |
|---|---|---|---|---|---|
| GS validation | quads | 18 / 3 | 7 / 0 / 0 / 11 / 0 | Venman 9, D2 5, freeway 2, CC 1, GS 1 | 7 of 18 |
| | triples | 33 / 4 | 29 / 0 / 0 / 4 / 0 | D2 23, Venman 6, freeway 3, GS 1 | 29 of 33 |
| GS test | quads | 123 / 9 | 55 / 2 / 0 / 66 / 0 | Venman 60, D2 38, freeway 15, GS 10 | 58 of 123 |
| | triples | 52 / 4 | 46 / 0 / 0 / 6 / 0 | D2 35, freeway 10, GS 7 | 46 of 52 |
| Freeway | quads | 318 / 4,271 | 85 / 18 / 0 / 214 / 1 | Venman 171, freeway 86, D2 43, GS 15, CC 3 | 101 of 318 |
| | triples | 307 / 4,593 | 141 / 1 / 0 / 165 / 0 | freeway 234, Venman 28, GS 24, D2 21 | 155 of 307 |
| Christ Church | quads | 20 / 15 | 13 / 0 / 1 / 6 / 0 | Venman 15, D2 4, CC 1 | 13 of 20 |
| | triples | 4 / 0 | 4 / 0 / 0 / 0 / 0 | D2 4 | 4 of 4 |
| Venman | quads | 53 / 44 | 13 / 7 / 3 / 29 / 1 | Venman 44, freeway 6, D2 3 | 16 of 53 |
| | triples | 103 / 88 | 100 / 0 / 0 / 3 / 0 | Venman 72, D2 31 | 100 of 103 |
| D2 | quads | 30 / 11 | 0 / 2 / 0 / 19 / 9 | D2 21, freeway 6, Venman 2, GS 1 | 10 of 30 |
| | triples | 5 / 6 | 4 / 0 / 0 / 0 / 1 | D2 5 | 5 of 5 |

Reading:

- **The forests at the common values are the rivals.** Venman and D2 extracted with the Boreas values hold 190-330
  objects per scan and 12,700-37,500 objects per km. A town query placed at a wrong pose in such a forest matches many
  objects by chance: the lost Glen Shields quad queries have a rival with a median count of 14-16 against a true group
  of 51-78, so the ratio rule (3 x) refuses some, and the forests' many candidates take vote groups: for 76 of the 141
  lost Glen Shields quad queries the true group is not among the 8 groups at all (the query has no chance to be
  answered). The bound alone refuses few: of the 1,066 lost queries (all rows), ratio rule alone 497, ratio and bound
  523, bound alone 30 (global term) and 4 (local term), answered elsewhere 12.
- **Without the dense forests** the losses mostly vanish (map `nof` = Boreas + Christ Church; map `all5bt` = the
  forests at their own "trunks" values, labelled, not one extractor): Glen Shields validation quads 378 / 371 / 371,
  test 3,739 / 3,704 / 3,700 (own / `nof` / `all5bt`); triples 391 / 385 / 384 and 3,817 / 3,805 / 3,804. The small
  rest (-7, -35 quads) comes from the Boreas part itself (not analysed per query; the two Boreas maps overlap, the
  joined part is denser there and p rises, section 2.1).
- **The ratio rule compares raw counts between places of different density.** This is the measured limit of the
  decision for a joint map; changing it is a method change (section 9).
- Christ Church is fragile on any map (weak counts at the ratio limit, docs/spires_e2e.md): `nof` gives 33 and 7
  found (own 27 and 4) without any forest; the yaw and offset of the part move bins and cells.

### 3.3 The variants of the joint map (found; wrong place in brackets)

| Pack | Method | Own | `all5`: apart | `all5b`: engine's stop list | **`all5bu`: union (reference)** | `nof`: Boreas + CC | `all5bt`: forests at "trunks" |
|---|---|---|---|---|---|---|---|
| GS validation | quads | 378 | 246 | 367 | **363** | 371 | 371 |
| | triples | 391 | 197 | 370 | **362** | 385 | 384 |
| GS test | quads | 3,739 | 2,716 (5) | 3,678 | **3,625** | 3,704 | 3,700 |
| | triples | 3,817 | 2,658 | 3,788 | **3,769** | 3,805 | 3,804 |
| Freeway | quads | 7,696 | 7,430 (4,280) | 11,895 | **11,649** | 11,926 | |
| | triples | 8,355 | 8,126 (4,410) | 12,693 (1) | **12,641** | 12,700 | |
| Christ Church | quads | 27 | 27 | 28 | **22 (1)** | 33 | 34 |
| | triples | 4 | 1 | 1 | **0** | 7 | 5 |
| Venman | quads | 511 | 409 (2) | 396 | **502 (1)** | | 237 -> 200 (trunks) |
| | triples | 436 | 443 | 444 | **421** | | 129 -> 101 (trunks) |
| D2 | quads | 658 | 623 | 629 | **639** | | 475 -> 389 (trunks) |
| | triples | 648 | 650 | 649 | **649** | | 533 -> 362 (trunks) |

- `all5` (Glen Shields and freeway apart): the 4,280 / 4,410 "wrong places" of the freeway are FN frames answered in
  the Glen Shields copy, and the 5 Glen Shields ones are answers in the freeway copy (43.5 km off in the joint frame,
  turned by the 149 deg between the two parts' yaws): the right place in the other copy. The ratio rule refuses many
  more (Glen Shields validation 378 -> 246; 131 of the 133 lost have their rival in the freeway copy).
- `all5b` (the engine's stop list over the whole map): Venman finds 106 quads fewer than with the union (54% of
  its quads removed); the freeway and Glen Shields gain a little (their share removed drops to 7-9%). One freeway triple answer
  is 1,469 m off inside the freeway (FC; count 43, rival 14, bound 10^-4.5): a false answer that the own map does not
  give.
- The forests at their own values ("trunks", 25-36 objects per scan) lose much more in the joint map (D2 475 -> 389
  quads, 533 -> 362 triples): with few objects per query the bound needs a lower chance rate, and H grew by
  log10 2 (256 -> 26,183 views). The common values find more on both forests on their own maps (Venman 511 against 237
  quads; D2 658 against 475) and keep it in the joint map.

### 3.4 Fall-off with the distance to the map drive

Freeway without FN (11,469 queries), quads, found / queries per band of the distance to the nearest freeway map
keyframe (the bands of docs/scale_plan.md section 10.4):

| m | 0-5 | 5-15 | 15-20 | 20-25 | 25-30 | 30-35 | 35-40 | 40-45 | 45-50 | 50-60 | 60-70 | 70-80 | 80-100 | 100-150 | > 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own map | 5,540 / 5,902 | 351 / 364 | 279 / 467 | 266 / 427 | 59 / 61 | 383 / 710 | 286 / 1,023 | 423 / 1,693 | 78 / 575 | 14 / 53 | 4 / 26 | 0 / 16 | 1 / 28 | 0 / 34 | 0 / 90 |
| joint `all5bu` | 5,426 | 348 | 269 | 255 | 55 | 369 | 275 | 386 | 54 | 9 | 3 | 0 | 1 | 0 | 0 |

The joint map costs 2% of the found at 0-5 m and about a third at 45-60 m (78 -> 54, 14 -> 9): the far queries have
weak true groups, and the rivals of the 318 lost freeway queries lie in Venman (171), the freeway (86) and D2 (43).

## 4. Leave one dataset out (step D)

Maps `loo-<dataset>`: the reference joint map without one dataset, every other part at its place in `all5b`, union
caches. The left-out dataset's queries are run against it; their truth is placed as in the full map (`--truth-like
all5bu`). Leaving out Glen Shields or the freeway leaves the other Boreas map in the same frame: an answer at the true
place through the other map is right (found), not false. Every other answer is a false answer. Runs `cross-loo-*`
(`report.py loo`, `tables/loo.md`).

| Left out | Queries | Method | Answers | Found (true place, through the other Boreas map) | Near | **False answers** (part they landed in) | Refused |
|---|---|---|---|---|---|---|---|
| Glen Shields | 523 + 4,442 | quads | 1,096 | 117 + 975 | 0 + 4 | **0** | 406 + 3,463 |
| | | triples | 1,306 | 151 + 1,153 | 0 + 2 | **0** | 372 + 3,287 |
| Freeway | 16,647 | quads | 4,398 | 4,398 | 0 | **0** | 12,249 |
| | | triples | 4,586 | 4,586 | 0 | **0** | 12,061 |
| Christ Church | 252 | quads | 1 | 0 | 0 | **1** (Venman; 21 of 40 objects matched, rival 7, bound 10^-2.1) | 251 |
| | | triples | 0 | 0 | 0 | **0** | 252 |
| Venman | 1,100 | quads | 0 | | | **0** | 1,100 |
| | | triples | 0 | | | **0** | 1,100 |
| D2 | 706 | quads | 0 | | | **0** | 706 |
| | | triples | 0 | | | **0** | 706 |

- **One false answer in 2 x 23,670 leave-one-out queries** (both methods): the Christ Church hall query `c3ac15360f90e316` with 40
  objects, answered in Venman, the same query and the same answer as in the full joint map (section 3.1). Its bound
  (10^-2.1) is just below the 10^-2 of the rule; its 21 matches lie in a dense forest.
- Leaving out Glen Shields or the freeway shows the overlap: the freeway map finds 117 of 523 Glen Shields validation
  queries (quads) at the true place, the Glen Shields map 4,398 freeway queries (mostly FN, the Glen Shields frames).
- The forests' queries are never answered in a town or on the freeway, and the town and freeway queries never in a
  forest, in any leave-one-out run.

## 5. Distractor test to 500 km (step E; cost and chance answers only)

**This test measures cost and chance answers only.** The distractors are copies of the maps on disk, not new places:
each copy is mirrored (y -> -y in its own frame), keeps a fixed random 80% of the objects, moves every kept object by
Gaussian noise of 0.05 m, and gets its own yaw and place (`--like all5b`: the real parts stay where they are in the
joint map). A proper rigid motion cannot map a scene onto its mirror image, so no query has a true match in a copy
unless the scene is mirror-symmetric; a mirrored town or forest has the same object statistics as the original and
many near-symmetric structures, so the copies are harder rivals than other real places would be (an estimate in the
pessimistic direction for recall). Maps: `e100` = reference + a 32 km stretch of the freeway + 1 Glen Shields copy
(102.2 km); `e250` = reference + 2 freeway copies, a 41 km stretch, 5 Glen Shields, 2 Venman and 2 D2 copies (249.2 km);
`e500` = reference + 7 freeway, 6 Glen Shields, 2 Venman, 2 D2 and 2 Christ Church copies (500.7 km, 4,653,980
objects).
Union caches (every copy with its own stop list, built by `build_engine` on the copy). One fixed sample of 2,060
queries: Glen Shields validation (all 523), every 20th freeway query (833), Christ Church (252), every 4th Venman (275)
and D2 query (177). Runs `cross-scale-e100`, `cross-scale-e250`, `cross-scale-e500` (killed at load; log
`data/work/demos/cross/logs/cross-scale-e500-v3_quat_nb_q.log`) (`report.py scale`, `tables/scale.md`); the reference
row is `cross-joint-all5bu` on the same 2,060 queries. Quads at every size, triples at 102 km. Times under load.

| Map | km | Map objects | Map quads | GPU map MB (per km) | Host RAM peak of the run | Found (GS val / freeway / CC / Venman / D2) | Near | Wrong place in a real part | **Answers in a distractor copy** | Candidates median / max | Queries at the 4 M cap | Engine ms median / p95 | Working MB median / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `all5bu` (sample) | 65.3 | 741,642 | 17,304,064 | 320 (4.91) | | 1,264 (363 / 589 / 22 / 127 / 163) | 5 | 2 | **0** | 188,300 / 2.8 M | 0 | 10.0 / 54.6 | 31 / 162 |
| `e100` | 102.2 | 1,101,335 | 25,348,421 | 467 (4.57) | 3.8 GB | 1,216 (329 / 576 / 22 / 126 / 163) | 5 | 2 | **0** | 241,368 / 3.1 M | 0 | 32.8 / 86.6 | 31 / 176 |
| `e250` | 249.2 | 2,443,767 | 55,429,653 | 1,013 (4.06) | 7.0 GB | 1,041 (276 / 535 / 24 / 125 / 81) | 2 | 2 | **0** | 471,519 / 6.4 M | 123 (all Venman) | 20.9 / 78.8 | 31 / 230 |
| `e500` | 500.7 | 4,653,980 | 103,610,413 | not loaded | **killed at 10.9 GB** (exit 137, 25 s into the load) | - | - | - | - | - | - | - | - |
| triples: `all5bu` (sample) | 65.3 | 741,642 | 33,347,211 triples | 432 (6.62) | | 1,264 (362 / 634 / 0 / 104 / 164) | 1 | 0 | **0** | 492,414 / 3.3 M | 0 | 31.8 / 67.4 | 97 / 219 |
| triples: `e100` | 102.2 | 1,101,335 | 48,628,632 triples | 630 (6.17) | 5.2 GB | 1,263 (361 / 634 / 0 / 104 / 164) | 1 | 0 | **0** | 749,158 / 4.6 M | 3 | 19.0 / 48.4 | 144 / 270 |

The triples lose nothing at 102 km (1,264 -> 1,263); their host RAM at load is 5.2 GB at 102 km (about 51 MB per km),
so a triple map above about 190 km does not load under the 10 GB rule (estimated); `e250` and `e500` were not run
with the triples.

- **No chance answer in a copy** at 102 and 249 km (the 2 wrong places in real parts are the Christ Church query in
  Venman and the Venman query inside Venman of section 3.1).
- **Recall falls with the map size**: 1,264 -> 1,216 -> 1,041 found (-18% at 249 km). 231 of the 232 queries lost at
  249 km still have the true group on top; the ratio rule refuses them against a rival in a copy (Glen Shields copies
  97, D2 copies 83, freeway copies 41). D2 halves (163 -> 81): its two mirrored copies hold the rivals.
- **Cost per query grows with the map**: median candidates 188,000 -> 241,000 -> 472,000 (x2.5 for x3.8 the map);
  123 Venman queries reach the 4 M candidate cap at 249 km (the cap then drops candidates; Venman still finds 125 of
  275). Engine time and the working memory median stay in the same range under load (the cap bounds the memory:
  largest 230 MB).
- **Map memory per km stays flat** (GPU 4.9 -> 4.1 MB per km; the copies keep 80% of the objects). The host RAM of the
  run grows with it: 3.8 GB at 102 km, 7.0 GB at 249 km (28-37 MB per km at load; the engine cache in RAM plus the
  conversions of `InplaceGrid`), and the 500.7 km map was killed at 10.9 GB.

## 6. Proposal: datasets to add next (step F; no download)

Facts from the providers' pages (looked up 2026-11-20; sources at the end of the section). "Estimated" = my
arithmetic. The extractor needs a level cloud (gravity from an IMU or a level vehicle LiDAR), range up to 100 m, and a
ground-truth pose per scan for the map builder and the evaluation. Rule for every new dataset: download one sequence,
extract the objects (about 1 MB per km of map, section 2.2), delete the clouds, then the next.

| Dataset | Extent | LiDAR, platform, gravity | Ground truth | Size | Licence | Access |
|---|---|---|---|---|---|---|
| **Boreas Road Trip, the 8 routes besides the freeway** | 57 sequences, 470 km of drives, about 71 km of distinct road (suburbs 10 x 7.9 km, industrial 5 x 5.4, urban 7 x 8.6, forest 4 x 16.4, farm 10 x 10.8, tunnel 10 x 1.9, skyway 5 x 11.1, regional 6 x 9.3) | Velodyne Alpha Prime 128 (the freeway's sensor, 245 m), car, level; Applanix | post-processed Applanix with RTX, 2-4 cm; 10-80 cm in tunnels and urban canyons | per sequence not stated; measured here: 82 GB for the 22,003 freeway map scans (one every 2.6 m), 1.4 GB per km; about 0.7 TB for 470 km at one scan per 2 m (estimated; per-file access lets the download skip the other scans) | CC BY 4.0 | `s3://boreas` (us-west-2, no sign-in) |
| **VBR** (Rome, 2024) | 40.7 km: car Campus 11.5, Ciampino 21.1; hand-held Spagna 2.0, Colosseum 2.2, Pincio 2.5, DIAG 1.5 | car Ouster OS1-64 (120 m); hand-held Ouster OS0-128 (55 m); SBG IMU (0.05 deg roll/pitch) | RTK-GNSS refined by LiDAR bundle adjustment, +-3 cm; the test halves have no public truth (use the train halves) | about 2 TB raw (ROS1 bags with cameras); LiDAR part not stated | CC BY-SA 4.0 (share-alike) | HTTPS per sequence (`vbr download`), no registration found |
| **Oxford Spires, the other sites** | Keble 5, Observatory Quarter 2, Blenheim Palace 5, Bodleian 2, New College 4 sequences (Christ Church 6); about 10 km in all (estimated, 24 x 400 m) | Hesai QT64 (60 m), hand-held backpack; IMU gravity (as Christ Church) | scans registered to a terrestrial laser map, 1-2 cm; only "core" sequences have truth | 1.3 TB for all sites | CC BY-NC-SA 4.0 (non-commercial) | Hugging Face, no gate found |
| **GrandTour** (ETH, ANYmal) | 49 missions of 3-7 min, more than 10 km; indoor, urban, forest, alpine, industrial, underground | Hesai XT-32 (120 m), Livox Mid-360 (40 m), VLP-16; legged (tilted body), 7 IMUs and GNSS/INS | total station + GNSS/INS fusion, mm level where the total station sees the robot (partial) | 2.11 TB | conflicting: MIT (Hugging Face card) and CC BY-SA 4.0 (project site) | Hugging Face; the site asks for an access request and agreement to its terms (lead to check) |
| Others (for the reviewers' list) | HeLiPR about 186 km (Google Form); NCLT 147 km, Segway HDL-32E (ODbL); KITTI-360 73.7 km (registration, CC BY-NC-SA 3.0); Wild-Places 33 km (hand-held VLP-16 turning at 45 deg: no upright single scans; we use the WildScenes submaps) | | | | | |

**Recommended order.**

1. **Boreas Road Trip routes** (one route at a time, extract and discard): the largest addition (470 km of drives, 71 km
   of new road), the same sensor and extractor values as the stored runs, CC BY 4.0, no sign-in. They share the Boreas
   frame with Glen Shields and the freeway, so they join the `boreas` part (section 2, finding 1) and test overlapping
   routes on purpose. The forest route (4 x 16.4 km) gives a driven forest at the common values.
2. **VBR, car sequences first** (32.5 km): another city and another LiDAR (Ouster OS1-64) at the common values; the
   hand-held sequences (8.2 km) with IMU levelling after that. Share-alike licence: derived maps carry CC BY-SA.
3. **Oxford Spires other sites** (about 10 km): small, hand-held, non-commercial licence; useful because Christ Church
   is the hard case (self-similar hall) and the other sites are mostly outdoor.
4. **GrandTour**: many environments, but small (10 km), a legged sensor, and a licence conflict and an access form;
   the lead should check the terms before any download.

With 1 and 2 the joint map holds about 600 km of drives (estimated: 65 + 470 + 41) in three cities on two continents.

Sources: VBR arxiv.org/html/2404.11322v1, github.com/rvp-group/vbr-devkit; GrandTour arxiv.org/html/2602.18164,
huggingface.co/datasets/leggedrobotics/grand_tour_dataset, grand-tour.leggedrobotics.com; Boreas arxiv.org/abs/2203.10168,
Boreas Road Trip arxiv.org/html/2602.16870, github.com/utiasASRL/pyboreas, registry.opendata.aws/boreas; Oxford Spires
dynamic.robots.ox.ac.uk/datasets/oxford-spires, huggingface.co/datasets/ori-drs/oxford_spires_dataset,
arxiv.org/html/2411.10546v2; HeLiPR sites.google.com/view/heliprdataset; NCLT robots.engin.umich.edu/nclt;
KITTI-360 cvlibs.net/datasets/kitti-360; Wild-Places csiro-robotics.github.io/Wild-Places.

## 7. What does not work, and what was not done

**Does not work (measured reason):**

- **Dense clutter of another dataset is a rival.** The forests at the common values hold 190-330 objects per scan; at a
  wrong pose they match 10-40 query objects by chance, and the ratio rule (raw counts, 3 x) and the 8 vote groups do not
  know that this part of the map is dense. Glen Shields test loses 114 found queries (quads, 3,739 -> 3,625), the
  freeway 318, and one hall query is answered in a forest (section 3).
- **Overlapping datasets placed apart** make one place appear twice (section 2, finding 1). Datasets that share a
  frame must share their place in the joint map.
- **The engine's stop list over the joint map** removes 54% of Venman's quads (section 2, finding 2).
- **Recall falls as similar places are added** (section 5: -18% at 249 km with mirrored copies), through the ratio
  rule; the copies are pessimistic rivals, but the direction is clear.
- **Query cost grows with the map**: candidates x2.5 at 249 km; the cap is reached at 249 km.
- **Host memory**: the engine's own build over a whole joint map needs 9.6 GB at 65 km; loading a map needs about
  28 MB of RAM per km (7.0 GB at 249 km); the 500.7 km map does not load under the 10 GB rule (killed at 10.9 GB).
- **Float32 count**: changes the count of 17% of the answers by 1-3 at 250 km from the map centre (section 2.1).
- Christ Church stays weak (27 of 252 on its own map; the ratio rule in the self-similar hall, as the user noted).

**Not done:**

- The float32 count fix and the 23-bit object index widening (decisions below); no engine change besides the warm-up.
- The triples in the distractor test above 100 km: their load needs about 51 MB of RAM per km (5.2 GB at 102 km), so
  `e250` would exceed the 10 GB rule (estimated); not run.
- An idle-machine timing (every time here is under load; command in section 8).
- More forest sessions (Venman V-03, Karawatha), the TreeLoc++ tree observations, query submaps, the CPU engine.
- No dataset was downloaded (step F is a proposal).
- The licence of DigiForests was not checked again.

## 8. Commands

Disk: the engine caches of the finished maps `all5`, `all5b`, `all5bt`, `nof` and `loo-*` were deleted after their
runs (budget); the landmark maps and placements stay in `data/work/demos/cross/maps/cross_joint/`, and the commands
below rebuild the caches (union caches in seconds, `all5b` in 10 minutes).

Environment: `export WORK_ROOT=<repo>/data/work BOREAS_ROOT=<repo>/data/boreas`; every Python process through
`scripts/tools/mem_run.sh` (at most 10 GB), every GPU job through `scripts/tools/gpu_lock.sh shared`.

    # step A: forest objects with the common values, forest maps, query packs, inventory
    OMP_NUM_THREADS=1 nice -n 10 scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/cross/forest_extract.py --workers 4
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py maps
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py packs
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py inventory
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py prebuild --map own:venman   # also d2, *_trunks
    # own maps (identity with the stored runs)
    scripts/cross/run_map.sh own:gs cross-own-gs 4      # with PACKS="gs-val gs-test"; own:fw (8 GB), own:cc, own:venman, own:d2 ...
    env -u PYTHONPATH uv run python scripts/cross/report.py identity --run cross-own-gs
    # step B: joint maps (apart: all5; reference: all5bu = union of the own caches; engine rule: all5b)
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/cross/cross.py joint --name all5 --parts gs fw cc venman d2
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/cross/cross.py joint --name all5b --parts boreas cc venman d2
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/cross/cross.py joint --name all5bu --parts boreas cc venman d2 --like all5b
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py union --map joint:all5bu
    scripts/cross/prebuild.sh all5b                     # the engine's own rule on the joint map (9.6 GB peak)
    env -u PYTHONPATH uv run python scripts/cross/precision.py --runs cross-own-gs:gs-val cross-own-gs:gs-test --every 2 --out precision_gs.csv
    # step C: every pack against a joint map, both methods
    scripts/cross/run_map.sh joint:all5bu cross-joint-all5bu 12
    env -u PYTHONPATH uv run python scripts/cross/report.py change --own cross-own-gs cross-own-fw cross-own-cc cross-own-venman cross-own-d2 \
        --joint cross-joint-all5bu cross-joint-all5bu cross-joint-all5bu cross-joint-all5bu cross-joint-all5bu --out change_all5bu.md
    # step D: leave one dataset out (places of all5b), truth from all5bu
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/cross/cross.py joint --name loo-gs --parts fw cc venman d2 --like all5b
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py union --map joint:loo-gs
    PACKS="gs-val gs-test" scripts/cross/run_map.sh joint:loo-gs cross-loo-gs 12 -- --truth-like all5bu
    # step E: distractor maps, union caches, the fixed sample
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/cross/cross.py joint --name e100 --parts boreas cc venman d2 \
        --like all5b --distractors fw:1:0-11500 gs:1
    scripts/cross/union.sh v3_quat_nb_q e100 e250 e500
    scripts/cross/run_scale.sh e100 v3_quat_nb_q 14
    env -u PYTHONPATH uv run python scripts/cross/report.py scale --runs cross-scale-e100 cross-scale-e250 --base cross-joint-all5bu
    # timing on the idle machine (the lead): exclusive lock, one job at a time
    scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py run \
        --map joint:all5bu --packs gs-val fw@20 cc venman@4 d2@4 --methods v3_quat_nb_q ours_gpu_tri_comb --run-id cross-idle-all5bu --gpu-gb 12

## 9. Decisions for the user and the lead

1. **Datasets that share a frame form one part** of the joint map (Boreas Glen Shields + freeway now; the other Boreas
   Road Trip routes later). Recommended: yes (section 2, finding 1; section 3.3).
2. **Stop list per dataset** (the union of the own maps' tuples, `all5bu`) as the joint map's rule, instead of the
   engine's rule over the whole map (`all5b`). Recommended: yes: it keeps each dataset's frozen selection, it is built
   one part at a time (bounded memory, a new dataset does not touch the others), and the forests keep their tuples.
   The engine-rule map finds a little more on the Boreas sets (Glen Shields test 3,678 against 3,625 quads; freeway
   11,895 against 11,649) and much less in Venman (396 against 502).
3. **Forests in the joint map**: with the common values they are dense clutter that costs the towns and the freeway
   (section 3.2); with their own values they lose themselves. Options: (a) keep the common values and accept the
   losses; (b) a density-aware rival in the decision (compare the rival's bound, not its raw count): a method change,
   to be designed and frozen on Glen Shields validation; (c) keep forests out of the road map. Not decided by me.
4. **Float32 count fix** (high and low float32 parts of every position, or positions relative to a tile origin; six
   kernels and the CPU engine; off by default, exact on today's maps): needed before maps of 250 km and more.
5. **23-bit object index** (pooled-pair and count keys): widen before 8.4 M objects (about 770 km of freeway, 550 km of
   town). The tie-break order stays the same, so today's answers do not change.
6. **Host memory per km of map** (load: about 28 MB per km for the quads; build with the engine's rule: 9.6 GB at
   65 km): a streamed build and a lighter cache format (int32 indices, no host copy of the descriptors after the GPU
   grid is built) are needed for 500 km under the 10 GB rule. Measured: the union build of 500.7 km needs 8.3 GB; the load
   of it was killed at 10.9 GB. The allocation is the whole-map construction of the lookup grid (`InplaceGrid`,
   `HashGrid`: all descriptors at once on the host, then on the GPU, where (from the code) the 103.6 M x 6 int64 cell indices take
   5 GB); a chunked construction is an engine change, not done here (rule: do not raise the limit; report).
7. **Query cost**: the candidates grow with the map; at 500 km a coarse first stage (the submaps or the hierarchical
   vote table of the scale plan, items S3 and S6) is needed if the time per query must stay flat.
8. **Step F**: which dataset first (my recommendation: Boreas Road Trip routes, then VBR car sequences); the lead to
   check the GrandTour terms before any download.
9. **Shared GPU**: four of my joint-map jobs at once filled the GPU on 2026-11-20 at about 14:00 (load-time scratch of
   6-7 GB each kept by the caching allocator); seven of my jobs failed with CUDA out of memory and were repeated; other
   agents' jobs at that time may have been hit. The driver now releases the cache after loading the map. The rule
   "shared below 4 GB" should hold the load-time peak too.
