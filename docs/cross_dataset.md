# One joint map of several datasets (cross-dataset localisation, first step)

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

@@ANSWER@@

## 1. Inventory (step A)

One extractor with one set of values for all datasets: today's `objects` (`landmarks/objects.py`) with the frozen
Boreas values (`max_footprint 4.0, min_extent_z 0.25, min_points 6, max_range 100`; minimum range 2.5 m, voxel 0.15,
height band 0.3-6 m), on a level cloud. Map = the map builder of Boreas (`landmarks.map.build_landmark_map`: keyframe
objects moved with the true pose, merged within 0.6 m, seen in at least 2 keyframes). Map length = the sum of the steps
between consecutive map keyframes; a step above 50 m (a jump between two parts of a route) is not counted.

@@INVENTORY@@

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
   the joint map twice, and the ratio rule refuses: @@APART@@ So datasets that share a frame form one part in their
   common frame (`data.COMBINED`: part `boreas` = Glen Shields + freeway; objects of both maps are kept, not merged).
   The other parts are disjoint by construction (Oxford, Brisbane, Switzerland).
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
| Candidate cap (4 M per query) | absolute | | @@CAP@@ |
| Number of vote groups (8 per query) | absolute | | @@GROUPS@@ |
| Engine cache on the host (`build_engine`, `engine_map`) | int64 tuples + float64 descriptors: 80 bytes per quad, 64 per triple; the whole array in RAM at load | | @@HOST@@ |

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
(46 km long) the count already lives with D up to about 25 km. This is a plain defect of precision. It was **not fixed**:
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
| Distractor map `e100` | 102.17 | 1,101,335 (10,800) | 25,348,421 | 467.3 (4.57) | | |
@@COSTE@@

- **Per km of map** (freeway density, the bulk of a road map): GPU 4.7 MB (quads) and 6.2 MB (triples); host files
  1.25 MB for the landmark map, 20 MB (quads) and 31 MB (triples) for the engine caches as the engine writes them
  (int64 indices, float64 descriptors), 16 and 25 MB in the union caches (int32 indices).
- **Building**: the engine's own rule on a whole joint map (`build_engine`: all map tuples of all views, then the
  stop list over all of them) peaked at **9.6 GB of RAM for the 65 km joint map** (`prebuild-all5b.log`, both methods;
  41.7 M triples before the stop list, about 230 bytes per triple). Under the 10 GB rule per process no larger joint
  map can be built that way. The union builder needs one part at a time plus the result: 4.0 GB for `all5bu` (both
  methods), 3.4 GB for `e100` (quads) @@BUILDE@@.
- **Per query**: the lookup visits every map tuple in the probed descriptor cells, so the candidates grow with the map
  (Glen Shields validation, quads: median 17,000 on its own map, 211,000 in the 65 km joint map; section 3). The
  candidate cap (4 M) bounds the working memory, not the growth below it. The query cost does not stay constant as
  the map grows: section 5.

## 3. Runs (step C)

@@RUNS@@

## 4. Leave one dataset out (step D)

Maps `loo-<dataset>`: the reference joint map without one dataset, every other part at its place in `all5b`, union
caches. The left-out dataset's queries are run against it; their truth is placed as in the full map (`--truth-like
all5bu`). Leaving out Glen Shields or the freeway leaves the other Boreas map in the same frame: an answer at the true
place through the other map is right (found), not false. Every other answer is a false answer. Runs `cross-loo-*`
(`report.py loo`, `tables/loo.md`).

@@LOOTABLE@@

## 5. Distractor test to 500 km (step E; cost and chance answers only)

@@SCALE@@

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

@@NOTDONE@@

## 8. Commands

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

@@DECISIONS@@
