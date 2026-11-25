# Cross-dataset LiDAR demo: facts for the documentation page

State of 2026-11-25. Every number comes from the documents and runs named in brackets. No number in this file comes
from a new run. Figures: `data/work/demos/cross/fig/example/` (script `scripts/cross/example_figs.py`, last section).

Abbreviations: LiDAR = light detection and ranging (a laser scanner); GPU = graphics processing unit; CPU = central
processing unit; IMU = inertial measurement unit; MB = megabyte (2^20 bytes); ms = millisecond.

## What the demo is

- One joint map holds the landmarks of five LiDAR datasets: 65.3 km of map drives, 741,642 landmarks.
- The method gets one LiDAR scan. It gets no dataset name and no prior pose. It returns a pose in the joint map, or
  no answer.
- The dataset of an answer follows from its position in the joint map. Only the evaluation reads it.
- Found = an answer within 2 m and 5 deg of the true pose. Near = another answer within 15 m. Wrong place = an
  answer more than 15 m from the true pose. Refused = no answer. No dense registration follows the answer.

## Datasets

The map of each dataset is built by one map builder: the landmarks of each map scan are moved with the true pose,
merged within 0.6 m and kept if two or more map scans see them. Map length = the sum of the steps between consecutive
map scans; a step above 50 m (a jump between two parts of a route) is not counted.
(docs/cross_dataset.md, section 1.)

| Dataset | Sensor platform, levelling | Map | Queries | Map length | Map landmarks | Landmarks per query (median) |
|---|---|---|---|---|---|---|
| Boreas Glen Shields | car, level LiDAR | one drive | 523 validation + 4,442 test scans of other drives | 4.51 km | 68,699 | 177 / 182 |
| Boreas Road Trip, freeway | car, level LiDAR | one drive | 16,647 scans of other drives | 57.36 km | 626,189 | 162 |
| Oxford Spires, Christ Church | hand-held, levelled with the IMU | sequence 02 | 252 scans of sequence 03 | 0.63 km | 2,776 | 32 |
| Wild-Places, Venman (WildScenes submaps) | hand-held, levelled from the scan | session V-01 | 1,100 submaps of session V-02 | 2.42 km | 30,853 | 213 |
| DigiForests, plot D2 | levelled from the scan | session 2023-03 | 706 scans of 2023-10 and 2024-07 | 0.35 km | 13,125 | 334 |
| **Joint map** | | | **23,670** | **65.28 km** | **741,642** | |

- Glen Shields and the freeway use one Boreas frame and share roads. They form one part of the joint map, in their
  common frame. The freeway query set includes 5,178 scans of Glen Shields drives (set FN). The freeway map alone
  does not hold these places; the Glen Shields map does.
- The other three datasets are separate parts. Each part is turned about the vertical by its own random angle and
  placed beside the others, 5 km apart (figure `cross_1_map.png`).

## Front-end

- One extractor with one set of values for all five datasets: the "objects" extractor (`landmarks/objects.py`) with
  the frozen Boreas values. No value was changed for any dataset.
- Steps: ground removal, voxel filter of 0.15 m, points 0.3 m to 6 m above the ground, range 2.5 m to 100 m,
  clusters of 6 points or more, footprint 4.0 m or less, height 0.25 m or more. One landmark per cluster, at its
  centroid.
- The cloud must be level. Boreas: the car LiDAR is level. Christ Church: the IMU gives the vertical. Forests: the
  ground plane and the axes of thin vertical clusters give the vertical (from the scan only).

(docs/cross_dataset.md, section 1.)

## Hash, vote and count

Two methods, both on the GPU, both unchanged from their Boreas configuration (`configs/cross/cross.toml`):

- **Triples** (`ours_gpu_tri_comb`): three nearby landmarks give 5 numbers in metres: the horizontal length of the
  longest pair, the place of the third landmark along and across that pair, and two height differences. The hash
  uses the known vertical. 20% of the map triples in the most crowded hash cells are removed (stop list).
- **Quads** (`v3_quat_nb_q8`, the quad reference): four nearby landmarks give 6 numbers in metres: the length of one
  pair and the places of the two other landmarks in the frame of that pair. These numbers do not change under any 3D
  rotation and translation. The vote bins hold the full 3D rotation (about 10 deg) and need no vertical. 10% of the
  map quads are removed (stop list). The map stores 8 bytes per quad.
- Both: the landmarks of a tuple are 4 m to 40 m apart. The lookup takes every map tuple within 0.8 m of the query
  tuple in hash space. Each candidate gives a pose; the poses vote in bins of 3 m. The 8 largest vote groups are
  fitted again, and the count of each group is the number of query landmarks within 0.8 m of a map landmark at the
  group pose.
- The joint map keeps the stop list of each dataset's own map (union of the own maps' tuples). A stop list over the
  whole joint map removes 54% of the Venman quads (docs/cross_dataset.md, section 2, finding 2).

## Decision

The group with the highest count is the candidate answer. The method answers only if both rules hold:

1. **Ratio rule:** the count is at least 3 times the count of the best group more than 5 m away.
2. **Bound:** the expected number of chance groups with this count is below 0.01. The bound is H x P(at least k of n
   query landmarks match by chance), with k the count, n the query landmarks, and p the chance rate of one match. p
   is measured on the map itself in cells of 40 m. H is the larger of the number of candidate poses and the number of
   map scans (26,183 in the joint map). A local term adds the same test at 32 poses shifted by 6 m to 18 m.

No threshold was changed for the joint map. (src/ellipse_recog/core/decision.py `decide_nfa`; docs/cross_dataset.md,
section 2.1.)

## Result: own map and joint map

Found on the dataset's own map -> found on the joint map. Sources:

- Joint map: run `ref2-cross-all5bu` (docs/scale_limits.md section 10.3, docs/scale_plan.md section 10.16). These are
  newer reference numbers than the run `cross-joint-all5bu` of docs/cross_dataset.md section 3.1; the only
  difference is one freeway triple query (12,641 there, 12,642 here).
- Own maps, Glen Shields and freeway: runs `ref2-gpu-*` (docs/scale_plan.md section 10.16). Newer than
  docs/cross_dataset.md section 3.1; the only difference is the freeway triples (8,355 there, 8,354 here).
- Own maps, Christ Church, Venman and D2: docs/cross_dataset.md section 3.1 (runs `cross-own-*`, made with the count
  before the current default; not repeated).

| Dataset | Queries | Triples: found own -> joint | Quads: found own -> joint | Near, joint (triples / quads) | Wrong place, joint (triples / quads) | Answer in another dataset |
|---|---|---|---|---|---|---|
| Glen Shields validation | 523 | 391 -> 362 | 378 -> 363 | 0 / 0 | 0 / 0 | 0 |
| Glen Shields test | 4,442 | 3,817 -> 3,769 | 3,739 -> 3,625 | 0 / 0 | 0 / 0 | 0 |
| Freeway | 16,647 | 8,354 -> 12,642 | 7,696 -> 11,649 | 1 / 10 | 0 / 0 | 0 |
| Christ Church | 252 | 4 -> 0 | 27 -> 22 | 0 / 0 | 0 / 1 | 1 (quads: a hall scan answered in Venman) |
| Venman | 1,100 | 436 -> 421 | 511 -> 502 | 0 / 3 | 0 / 1 (47 m off, inside Venman) | 0 |
| D2 | 706 | 648 -> 649 | 658 -> 639 | 3 / 14 | 0 / 0 | 0 |

- No wrong place on any own map.
- In the joint map, 2 of the 2 x 23,670 queries get a wrong-place answer, both with quads. One of them lies in
  another dataset: the Christ Church hall scan `c3ac15360f90e316` (40 landmarks, 21 matched, rival group 7, bound
  10^-2.07, just below the limit of 10^-2) is answered in Venman.
- No town or freeway scan is answered in a forest. No forest scan is answered in a town or on the freeway.
- The not-in-map scans of Glen Shields (set E, 109 + 615) get no answer in the joint map.
- Freeway gain: the Glen Shields map in the same part finds the set FN (5,178 scans): 4,371 found with triples,
  4,199 with quads. The other freeway sets (11,469 scans) give 8,271 (triples) and 7,450 (quads) found in the joint map.
- Losses: the two forests, extracted with the Boreas values, hold 190 to 330 landmarks per scan. At wrong poses they
  match many query landmarks by chance. Their groups take vote groups and make rival groups for the ratio rule
  (docs/cross_dataset.md, section 3.2). Without the forests, Glen Shields loses 7 (validation) and 35 (test)
  queries with the quads.

## Leave one dataset out

Each dataset is left out of the joint map once, and its queries are run against the rest (docs/cross_dataset.md
section 4, runs `cross-loo-*`; quads `v3_quat_nb_q` with 16-byte quads, which give the same answers as the 8-byte
quads; both methods with the count before the current default; not repeated).

- 1 false answer in 2 x 23,670 queries: the same Christ Church hall scan, answered in Venman (quads).
- Glen Shields left out: the freeway map, in the same frame, finds 117 of 523 validation and 975 of 4,442 test
  scans at the true place (quads); 0 false answers.
- Freeway left out: the Glen Shields map finds 4,398 (quads) and 4,586 (triples) freeway scans at the true place
  (mostly set FN); 0 false answers.
- Christ Church, Venman or D2 left out: no answer, except the one Christ Church scan above.

## Map size

Run `ref2-cross-all5bu` (manifest), map files in `data/work/demos/cross/`:

| Item | Quads (8-byte) | Triples |
|---|---|---|
| Map tuples after the stop list | 17,304,064 | 33,347,211 |
| GPU memory of the loaded map | 185.4 MB (2.84 MB per km) | 418.8 MB (6.41 MB per km) |
| GPU peak during the map load | 305 MB | 522 MB |
| Tuple file on disk (32-bit indices) | 1,101 MB (16.9 MB per km) | 1,699 MB (26.0 MB per km) |
| Lookup layout file on disk | 151.5 MB (2.3 MB per km) | 384.9 MB (5.9 MB per km) |

The landmark map file (`landmarks.npz`, all five datasets) is 71.6 MB (1.10 MB per km).

## Time per query

- **GPU, joint map** (run `ref2-cross-all5bu`; the engine after the landmarks are given, without the extractor;
  measured under load, load average 6 to 10 on 16 threads; docs/scale_limits.md section 10):

  | Method | Median over all 23,670 queries | 95th percentile | Median per dataset: Glen Shields val / test / freeway / Christ Church / Venman / D2 |
  |---|---|---|---|
  | Triples | 12.3 ms | 29.5 ms | 17.1 / 13.6 / 11.5 / 22.6 / 30.5 / 13.2 ms |
  | Quads | 10.7 ms | 29.6 ms | 14.9 / 10.0 / 10.2 / 12.9 / 52.1 / 15.6 ms |

  GPU working memory per query: median 18 to 92 MB (triples) and 31 to 95 MB (quads) per dataset; largest 244 MB.
- **GPU, joint map, idle machine:** not measured.
- **CPU, joint map:** not measured (the CPU engine was not run on the joint map). For scale: on the freeway map alone,
  the quad reference on the CPU takes 31.0 ms median (8-byte quads, vectorised code, 8 threads, idle machine;
  docs/scale_plan.md section 10.12).
- **Extractor:** 0.22 s to 0.26 s per Boreas scan on one CPU thread (docs/scale_plan.md section 10.12); 0.09 s to
  0.17 s per forest scan (docs/cross_dataset.md section 1).

## Limits

- **Dense clutter of another dataset:** the ratio rule and the 8 vote groups compare raw counts between places of
  different density. With the forests at the Boreas values in the map, Glen Shields test loses 114 found queries
  (quads, 3,739 -> 3,625) and the freeway sets other than FN lose 234 (quads, 7,684 -> 7,450); one hall scan is
  answered in a forest.
- **Christ Church is weak** on any map (27 of 252 on its own map with quads, 4 with triples): few landmarks per scan
  (median 32) in a self-similar hall.
- **Datasets that share a frame must share a part.** Placed apart, one road appears twice and the ratio rule refuses
  (Glen Shields validation, quads: 246 found against 363).
- **Recall falls as similar places are added** (distractor test with mirrored copies of the maps, fixed sample of
  2,060 queries, quads): 1,264 found at 65.3 km, 1,216 at 102 km, 1,041 at 249 km (docs/cross_dataset.md section 5),
  1,018 at 500.7 km (run `ref2-e500`, docs/scale_limits.md section 10.4). No answer lands in a copy at any size.
- **Query cost grows with the map:** median candidates 188,000 at 65 km, 732,500 at 500 km; 196 Venman queries reach
  the cap of 4 million candidates at 500 km (docs/scale_plan.md section 10.14).
- **Memory for larger maps** (docs/scale_plan.md sections 10.14 and 10.16): the 500.7 km map loads with 2.56 GB of
  host memory and 1,062 MB of GPU map (8-byte quads). The first load of a map builds the layout file on the host
  (38 bytes per tuple: 10 GB at about 1,250 km of quads). The 8-byte quads hold up to 2^25 map landmarks (about
  3,000 km of freeway); above it the 16-byte form is used. The triples were not run above 102 km.
- **Times** are under load; no idle timing and no CPU timing exist for the joint map.

## Figures and the example queries

Files in `data/work/demos/cross/fig/example/` (`scripts/cross/example_figs.py`; `lookup` runs the method on the five
queries below on the GPU, `figs` draws). The method of the run `ref2-cross-all5bu` was run again on these queries
alone; each answer equals the stored one exactly (pose difference 0). Each example is the found query with the median
count of its dataset (triples; Glen Shields from the test split; freeway from the sets other than FN, answered in the
freeway map). The true pose is used only to choose the example and to mark it.

| File | Query | Method | Result | Matched |
|---|---|---|---|---|
| `cross_lookup_glen_shields.png` | Glen Shields test, set C, `boreas-2021-09-14-20-00`, LiDAR time 1631664431669296 (`5f7669867929af33`) | triples | found, 0.025 m, 0.14 deg | 111 of 203 |
| `cross_lookup_freeway.png` | freeway, set FA, `boreas-2025-08-13-11-52`, LiDAR time 1755102651787842 (`c187f0d55734d160`) | triples | found, 0.086 m, 0.04 deg | 95 of 141 |
| `cross_lookup_venman.png` | Venman V-02, submap `1623371628.773801365.bin` | triples | found, 0.40 m, 1.45 deg | 148 of 325 |
| `cross_lookup_d2.png` | D2 2024-07, scan `cloud_1720536569_882855000.pcd` | triples | found, 0.22 m, 0.31 deg | 243 of 344 |
| `cross_lookup_wrong_dataset.png` | Christ Church hall (`c3ac15360f90e316`) | quads | wrong place in Venman, 5,274 m from the truth in the joint frame | 21 of 40 |

- `cross_1_map.png`: the joint map from above (km), one colour per dataset, with a zoom on Glen Shields and on the
  three small datasets.
- Each lookup figure: (a) the query landmarks in the sensor frame (levelled for the hand-held and forest data),
  matched and not matched; (b) the joint map near the answer with the query placed by the answered pose, the answered
  pose and the true pose; (c) the whole joint map with the answered place, the true place and the vote groups of
  this query (size by count).
- `banner_example.npz`: the Glen Shields example for `scripts/viz/banner.py` (positions in metres in the joint frame;
  map subsample of 60,000 landmarks with at least 3,000, or all, per dataset).
