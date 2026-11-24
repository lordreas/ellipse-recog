# Object landmarks between drone and satellite (agent "objects", night 2026-11-24)

Brief: `data/work/demos/_status/brief_objects.md`; rules: `data/work/demos/_status/agent_rules_v5.md`. Progress:
`data/work/demos/_status/objects.md`. Run ids `ob-*` (per-query files in `data/work/demos/aerial/results/`).
Earlier state: `docs/sat_features.md` (the bar), `docs/aerial_satellite.md` section 15. Tune part only (204 queries),
flight-area satellite map (zoom 19, 1.27 km2); no extraction over the large map, no report run. Every number with
"found again", "IoU" or "true / wrong" uses the ground truth (diagnosis, ORACLE side); the engine runs do not.

**Result.** No object type replaces the Harris corners in the engine. Two types beat the corners in found again
against chance: road centre-line points of a road network (0.58 found again at a chance share of 0.03; Harris 0.48 at
0.12, and 0.29 at 0.03 when thinned to the same density) and centroids of building patches (0.41 at 0.007). Neither
helps the engine on the flight-area map: in the count set 120 -> 112 found single images, mixed into the triples
120 -> 69 / 109, alone 1 / 15 found with 3 / 2 wrong places. Road junctions, land-cover junctions, SAM segment
junctions and vegetation patches are far below the bar (found again 0.00-0.15). The road mask itself agrees well
between the views (IoU 0.57 at the true pose, 0.04 at a random pose); as a verification score of the 2,460 km2
hypothesis list it separates the true hypothesis from the best wrong one in 81-114 of 158 queries, against 158 for
the gradient score, and in none where the gradient score does not (section 6). Plot:
`data/work/demos/aerial/fig/night2/objects_found_again.png`.

## 1. Method

**Networks** (separate environment `data/work/envs/objects`: torch 2.15, transformers 5.24,
segmentation_models_pytorch 0.6; `scripts/aerial/ob_seg.py`; no image leaves this machine and no image or overlay
was viewed: every choice below is a number):

| Name | Model | Weights, licence | Classes | Input |
|---|---|---|---|---|
| `roads` | U-Net, ResNet34 encoder | Hugging Face `Rafael990/unet-roads`, CC-BY-SA-4.0 (SpaceNet 3 + OpenAerialMap drone images, 0.3 m; labels = OSM centre lines buffered to 6 m) | road probability | 0.3 m, tiles of 256 |
| `loveda` | SegFormer-B5 | `IgorNer/segformer-b5-loveda` (safetensors); **no licence in the repository**, LoveDA data CC BY-NC-SA 4.0, SegFormer weights NVIDIA research licence: **for this test only, not for a released method** | LoveDA: 1 background, 2 building, 3 road, 4 water, 5 barren, 6 forest (index 0 = no data; agriculture absent) | 0.3 m, tiles of 512 |
| `loveda2` | SegFormer-B2 | `wu-pr-gw/segformer-b2-finetuned-with-LoveDA` (no licence stated) | the 7 LoveDA classes + no data | 0.3 m, tiles of 512 |
| SAM | SAM ViT-B automatic masks | `facebook/sam-vit-base`, Apache-2.0 (local cache) | class-free segments | 1024 px of a 0.25 m image |

The class names in the config of `loveda` are shifted by one. Checked with two independent masks on the map side
(`scripts/aerial/ob_agree.py`): of the pixels of index 2, 0.73 lie inside the Microsoft building footprints (all
pixels: 0.06); of index 3, 0.91 lie inside the road mask of `roads` (all pixels: 0.06). The names above are the
checked ones.

Both images at 0.25 m per pixel (the image cache of `docs/aerial_satellite.md` section 15): the levelled drone image
(measured height) and, for the map, the mosaic of the zoom-19 chunk cores of the flight area (1.27 km2 valid). The
network sees the image resampled to 0.3 m in overlapping tiles (stride 3/4, smooth blending); probabilities are
resampled back to 0.25 m. Invalid drone pixels are inpainted before the network.

**Objects** (`scripts/aerial/ob_objects.py`, the same rule on both sides; det_run.py format, so `diag.py` and the
engine read them as `det` variants; names `ob_<type>_<source>`):
- road junctions `rj`: road mask (probability >= 0.5, closed 1 m, components < 30 m2 and holes < 20 m2 removed),
  skeleton (scikit-image), spurs below 6 m pruned, clusters (2 m) of skeleton pixels with >= 3 neighbours whose
  annulus of 3-8 m holds >= 3 arms; attributes: arm directions (mod 360 deg) and number of arms. Variant `_s3`: spurs
  below 3 m, annulus 2-5 m.
- road centre-line points `rc`: the pruned skeleton, one point every 5 m (greedy by probability), direction = main
  axis of the skeleton within 3 m (mod 180 deg).
- land-cover junctions `lj`: arg-max class map, regions below 25 m2 (`_m100`: 100 m2) merged into the nearest
  region; 2 x 2 blocks with >= 3 classes, clustered within 2 m; attributes: the class set within 2 m, boundary
  directions.
- SAM segment junctions `sj_a<A>`: the masks painted largest first (a smaller mask on top), only masks of >= A m2;
  2 x 2 blocks with >= 3 segments (no-segment does not count).
- patches `vb` / `bb`: connected components of the forest / building class (opened 0.5 m) of 10-400 m2 (`vb`;
  `_big`: 100-2,000 m2) / 20-600 m2 (`bb`) that do not touch the border of the valid area; centroid, size = sqrt(area).

**Found again and chance** (`scripts/aerial/ob_study.py`, as `dir_study.py` / `diag.py`): found again = share of the
drone objects with a map object within r at the true pose (mean over the images with at least one object, as
`diag.py`); chance = the same at 100 random poses per image. The chance pose of `core.diagnose.chance_level` puts
the query centroid on a random map object; for a query with one object that always finds it (road junctions: chance
0.54). Here the chance pose puts the image nadir at a uniform random place of the map (10 m grid, 60 m from the
edge), random heading. Under this rule the Harris bar reads **0.481 / 0.115** (with the landmark rule 0.481 / 0.146,
the published 0.48 / 0.15). Corners thinned to the strongest share f of every image and map file (`harris05_d5k_ow4:f`)
give the corner curve at the density of each object type. Attribute tests on the nearest pair within r, true kept /
chance kept, bits = log2 of the ratio. "Few buildings": the 45 tune images with at most 6 Microsoft footprints (tune
median 8; the report half has a median of 3).

## 2. Do the segmentations survive drone to satellite? (tune, truth side; `ob_agree.py`)

Per class: the drone class map against the map class map sampled at the true pose / at a random pose (2 per image),
IoU summed over the 204 images (`diag/ob_agree_<seg>.json`):

| Network, class | Share of pixels drone / map | IoU true pose | IoU random pose |
|---|---|---|---|
| `roads`: road | 0.087 / 0.066 | **0.573** | 0.037 |
| `loveda`: building | 0.105 / 0.120 | 0.496 | 0.041 |
| `loveda`: road | 0.032 / 0.032 | 0.484 | 0.014 |
| `loveda`: forest | 0.202 / 0.207 | 0.494 | 0.082 |
| `loveda`: background | 0.650 / 0.633 | 0.676 | 0.473 |
| `loveda2`: building / road / forest | | 0.511 / 0.182 / 0.398 | 0.039 / 0.006 / 0.060 |

- The road mask of the road network agrees best (0.57). The LoveDA classes agree at about 0.5; agriculture,
  barren and water are nearly absent in the drone images (the fields are labelled background).
- Over the whole mosaic LoveDA labels 0.17 of the pixels barren, but only 0.01 under the tune drone images: the
  barren areas lie outside the tune footprints.

## 3. M1: road objects (tune, truth side, r = 3 m unless named; `diag/ob_study.json`)

| Object type | Map per km2 | Per image (mean) | Images with >= 1 / >= 3 | Found again | Chance | Few buildings: found / chance | Attribute: true kept / chance kept |
|---|---|---|---|---|---|---|---|
| **Harris 0.5 m, 5,000 per km2 (the bar)** | 4,807 | 71 | 204 / 204 | **0.481** | **0.115** | 0.450 / 0.114 | o4 direction 10 deg: 0.86 / 0.22 |
| Harris, strongest 25% | 1,200 | 18 | 204 / 204 | 0.291 | 0.030 | 0.249 / 0.030 | 0.92 / 0.22 |
| Harris, strongest 10% | 478 | 7.1 | 204 / 204 | 0.167 | 0.012 | 0.078 / 0.013 | 0.98 / 0.22 |
| Harris, strongest 1% | 63 | 1.0 | 195 / 0 | 0.026 | 0.002 | | |
| road junctions (`rj_roads`) | 24 | 0.4 | 54 / 5 | 0.017 (pooled 0.051) | 0.001 | 0 of 6 | same arm count 1.00 / 0.80 |
| road junctions, short arms (`rj_roads_s3`) | 28 | 0.7 | 79 / 15 | 0.131 (pooled 0.154) | 0.001 | 0 of 10 | 2 arms within 15 deg: 0.68 / 0.20; all arms: 0.18 / 0.10 |
| road junctions, LoveDA road class (`rj_lv5`) | 2 | 0.02 | 4 / 0 | 0.000 | 0.000 | | |
| **road centre-line points (`rc_roads`)** | 1,193 | 26 | 199 / 198 | **0.579** | **0.031** | 0.379 / 0.030 | road direction 10 deg (mod 180): **0.86 / 0.11** |
| road centre-line points, LoveDA (`rc_lv5`) | 509 | 14 | 165 / 159 | 0.587 (pooled 0.631) | 0.013 | 0.556 / 0.013 | 0.87 / 0.10 |

At 5 m: road centre-line points 0.716 / 0.061, Harris 0.724 / 0.246; road junctions 0.017-0.136 / 0.002-0.003.

- **Road junctions are below the bar** (found again 0.02-0.15 against 0.48, and 0.4-0.7 per image): the junction of
  a skeleton depends on every gap and spur of the mask (probable reason, not measured), although the mask agrees at
  IoU 0.57. Stopped.
- **Road centre-line points beat the bar in found again against chance**: 0.58 at a chance share of 0.03, twice the
  corners at the same density (0.29 at 0.03), and their direction keeps 0.86 of the true pairs against 0.11 of the
  chance pairs (3.0 bits; the corner direction mod 90 deg: 1.9 bits). Caveat: a point on a line slides along it; with
  one map point every 5 m, a drone point within about 2 m of a mapped road counts as found again. The position along
  the road carries no information (the engine result below shows it).
- In the images with few buildings the road points are found again less often (0.38 against 0.62); the corners
  hardly change (0.45 against 0.49).

## 4. M2: land-cover junctions and class-free segments

| Object type | Map per km2 | Per image | Images with >= 1 / >= 3 | Found again 3 m / 5 m | Chance 3 m / 5 m | Attribute: true kept / chance kept |
|---|---|---|---|---|---|---|
| LoveDA junctions, regions >= 25 m2 (`lj_lv5`) | 76 | 1.9 | 128 / 64 | 0.027 / 0.070 | 0.001 / 0.004 | class set: 1.00 / 0.21 (2.2 bits) |
| LoveDA junctions, regions >= 100 m2 (`lj_lv5_m100`) | 38 | 1.0 | 91 / 31 | 0.048 / 0.077 | 0.001 / 0.002 | class set: 1.00 / 0.38 |
| LoveDA-B2 junctions (`lj_lv2`) | 36 | 0.4 | 28 / 10 | 0.000 / 0.000 | 0.001 / 0.002 | |
| Harris, strongest 2% (same density) | 89 | 1.4 | 204 / 0 | 0.051 / 0.071 | 0.002 / 0.006 | |

- **Land-cover junctions are below the bar** and not better than corners thinned to the same density. The class
  set of a junction survives (1.00 of the true pairs), but the junction points do not. Probable reason (not
  measured): a point where three classes meet depends on three boundaries, and each class agrees only at IoU 0.5.

**Class-free segments (SAM ViT-B, `scripts/aerial/ob_sam.py`, `ob_sam_bd.py`).** Are large segments more stable
than small ones? Automatic masks (32 x 32 points, predicted IoU >= 0.86, stability >= 0.92) on the 204 tune drone
images and the 99 chunk windows of the map (160 m; junctions and boundaries kept in the 120 m cores). Partitions
with all masks or only masks of at least A m2 (larger first, a smaller on top):

| Minimum segment area | Drone segments per image (median) | Covered drone / map | Junctions: map per km2, per image | Junctions found again 3 m / chance | Boundary within 2 m of a map boundary: true pose / random pose |
|---|---|---|---|---|---|
| all | 226 | 0.54 / 0.34 | 351, 52 | 0.030 / 0.009 | 0.140 / 0.059 |
| >= 100 m2 | 24 | 0.26 / 0.27 | 76, 3.9 | 0.004 / 0.002 | 0.050 / 0.019 |
| >= 500 m2 | 0 | 0.00 / 0.20 | 32, 0.1 (8 images with one) | 0.000 / 0.000 | (no drone segment) |

- **Large segments are not more stable**: their boundaries agree less often (0.05 against 0.14 for all segments, at
  2.6 and 2.4 times chance), and SAM gives almost no segment of 500 m2 or more in a drone image (median 0; 8 of 204
  images have a junction of such segments) while it covers 0.20 of the map with them.
- SAM finds 52 junctions per drone image but 351 per km2 (about 4 per drone footprint) on the map: the two views
  are cut differently. Junctions of SAM segments are below the bar (0.03 against 0.48).
- Cost: 6.7 s per drone image and 181 s per km2 of map on the GPU, under load.

## 5. M3, own idea: isolated vegetation patches (and building patches)

Stated before the test (progress file, 22:32): "isolated vegetation blobs (LoveDA forest class components of 10-400
m2, centroid, area as attribute): objects that exist in fields, where corners are few". Building patches (the same
rule on the building class, 20-600 m2) were measured with the same script as a control of the rule.

| Object type | Map per km2 | Per image | Images with >= 1 / >= 3 | Found again 3 m / 5 m | Chance 3 m / 5 m | Few buildings: found / chance | Area ratio <= 2: true kept / chance kept |
|---|---|---|---|---|---|---|---|
| vegetation patches 10-400 m2 (`vb_lv5`) | 144 | 4.0 | 195 / 153 | 0.095 / 0.178 | 0.003 / 0.010 | 0.059 / 0.003 | 0.70 / 0.37 |
| vegetation patches 100-2,000 m2 (`vb_lv5_big`) | 84 | 2.1 | 182 / 73 | 0.056 / 0.097 | 0.002 / 0.006 | 0.028 / 0.002 | 0.85 / 0.42 |
| building patches 20-600 m2 (`bb_lv5`) | 283 | 8.4 | 204 / 204 | **0.407** / 0.592 | **0.007** / 0.020 | 0.328 / 0.006 | 0.91 / 0.42 |
| Harris, strongest 5% (similar density) | 241 | 3.6 | 204 / 195 | 0.071 / 0.103 | 0.006 / 0.016 | 0.007 / 0.006 | |

- **Vegetation patches are below the bar** (0.10 against 0.48), a little above corners at the same density (0.07),
  and weaker in the images with few buildings (0.06). Stopped.
- Building patches are found again almost as often as the corners at a sixteenth of the chance share (0.41 at 0.007),
  six times the corners at the same density. They exist only where buildings are (8.4 per image on tune; the
  report half has a median of 3 buildings per image).

## 6. M3, idea of the lead: road-mask agreement as a verification score (2,460 km2 hypothesis list, tune)

Stated before the test (progress file, 22:32). A point on a road slides, but a mask comparison at a hypothesis
pose needs no points. `scripts/aerial/ob_roadcheck.py`: the road network on the drone image and on the satellite
crop at each of the first 100 hypotheses of `pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa`
(2,460 km2, single images; crops as `aerial/imgcheck.SatSampler` cuts them, 16 m margin); at 0.5 m over all shifts
up to 16 m: `zncc` (masked zero-mean normalised correlation of the road probabilities) and `iou` (IoU of the road
masks, probability >= 0.5); per score the peak within 3 m and z = (peak - mean) / std over the shifts of 6-16 m, as
the gradient score. Evaluation `scripts/aerial/ob_roadcheck_eval.py` (labels as `ic_eval.py`; the gradient score =
the frozen `mean_z` of `ic-scores-h1000-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-gpu05.npz`). Per-query file
`results/ob-roadcheck-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-n100-eval.csv`.

The true hypothesis is among the first 100 for 158 of 204 queries. Queries where the best true hypothesis scores
above the best wrong one (beyond 50 m) among the first 100:

| Score | All (158) | Few buildings (31 of 45) | Many buildings (127 of 159) | True / best wrong, median |
|---|---|---|---|---|
| gradient `mean_z` (frozen image check) | **158** | **31** | **127** | 13.8 / 3.2 |
| road `zncc` peak | 114 | 17 | 97 | 0.93 / 0.83 |
| road `zncc` z | 52 | 5 | 47 | 2.21 / 2.37 |
| road `iou` peak | 99 | 12 | 87 | 0.79 / 0.62 |
| road `iou` z | 81 | 8 | 73 | 2.71 / 2.56 |

- **The road agreement does not separate**: the best wrong hypothesis of 100 has a road IoU of 0.62 (median; true
  0.79). The road score separates no query that the gradient score does not separate (0 of 158; the gradient
  separates all 158). Probable reason (not measured): the hypotheses of the vote share the heading of the true pose,
  and a straight road matches every straight road of the same direction; the mask has the same sliding problem as
  the road points.
- Decision with the road score alone (tail threshold, p = 1e-3, from the other half): `iou` z finds 28 and answers 3
  wrong places; the gradient rule finds 156 with 0 wrong places (frozen threshold 5.057: the same 156). The rule
  "gradient, else road" finds the same 156 with 0 wrong places: no query that the gradient rule refuses passes the
  road threshold.
- Not run: the not-in-map control list (the score does not separate on the in-map list) and lists of 300 / 1,000.
- Cost: 43 ms per hypothesis under load (tile decode, the network on the drone footprint plus 16 m, about 134 x 154 m,
  and the FFT scores on one core), against 3.0-3.6 ms of the gradient score on the GPU.

## 7. Engine runs on the flight-area map (tune, 204 single images; found / wrong place)

CUDA triples, the frozen values with lookup tolerance 2.5 m (`configs/aerial/ft/c64_h25_f10n10.toml`), dense count
set `d_harris05_d12k_ow4_z19` unless named; `scripts/aerial/ob_runs.sh`; variants in `configs/aerial/variants.toml`
(`d_ob_rc_roads`, `u_h5ko4_rc`, `u_cd12k_rc`, `d_ob_bb_lv5`, `u_h5ko4_bb`, `u_cd12k_bb`). The lead recomputed the
four road counts from the per-query files.

| Run id `ob-tune-F-...-s0` | Triples | Count set | Found | Near | Wrong place | True group first | Engine ms (median, under load) |
|---|---|---|---|---|---|---|---|
| `ref_h25_cd12k` (reference) | Harris 5k | Harris 12k | **120** | 0 | 0 | 150 | 85 |
| `cnt_cd12k_rc` | Harris 5k | Harris 12k + road points | 112 | 0 | 0 | 147 | 145 |
| `tri_h5k_rc_cd12k` | Harris 5k + road points | Harris 12k | 69 | 0 | 0 | 84 | 166 |
| `rc_alone` | road points | road points | 1 | 0 | **3** | 3 | 128 |
| `rc_alone_p180` (direction period 180 deg, `configs/aerial/ob/c64_h25_f10n10_p180.toml`) | road points | road points | 1 | 0 | **2** | 3 | 75 |
| `cnt_cd12k_bb` | Harris 5k | Harris 12k + building patches | 112 | 0 | 0 | 149 | 113 |
| `tri_h5k_bb_cd12k` | Harris 5k + building patches | Harris 12k | 109 | 1 | 0 | 143 | 71 |
| `bb_alone` | building patches | building patches | 15 | 0 | **2** | 43 | 43 |

- **No object type helps the engine.** In the count set the road points raise the count of the true group (median
  63 -> 71) and the count elsewhere as much (28 -> 34); the bound weakens (median log10 NFA -5.7 -> -4.7) and 13
  queries are lost, 5 gained. Measured reason: along a road the shifted poses of the local term also find road points
  (a point slides along the line), so the road points add as much to the chance side as to the true side.
- Road points alone answer 3 wrong places (2 of them turned by 90 deg: with the period 90 deg of the frozen config a
  road and a perpendicular road agree); with the period 180 deg still 2 wrong places, 1 found.
- Building patches alone: 15 found, 2 wrong places (8 patches per image make few triples); mixed: 109, count set: 112.
- Not run on 25 km2: the brief asks for it when a type beats the bar; I skipped it because every variant loses on
  the flight-area map, and the road network over 25 km2 needs a new tile rendering (reported to the lead with M1).

## 8. Plot

`data/work/demos/aerial/fig/night2/objects_found_again.png` (`scripts/aerial/ob_plot.py`): found again against the
chance share at 3 m (log axis), one point per object type; the black star is the Harris bar (5,000 per km2) and the
grey line the same corners thinned to their strongest 1-100% (the corner curve at each density). Points above the
line are found again more often than corners of the same chance share: road centre-line points (both networks) and
building patches; the junction types, SAM junctions and vegetation patches lie near or below it.

## 9. What does not work, and why (measured)

| Idea | Measured result | Measured beside it |
|---|---|---|
| road junctions of a road network | found again 0.02-0.15, 0.4-0.7 per image | the junctions do not repeat although the mask does (IoU 0.57) |
| land-cover junctions (LoveDA) | 0.03-0.05; no better than corners at the same density | each class agrees at IoU about 0.5; the class set survives (1.00) but the point does not |
| SAM segment junctions, large segments | 0.03 (all), 0.004 (>= 100 m2) | the views are cut differently (52 junctions per drone image, 4 per drone footprint on the map); boundaries of large segments agree less (0.05 against 0.14) |
| road centre-line points in the engine | count set 112, triples 69, alone 1 found + 3 wrong (ref 120) | a point slides along its road: the count elsewhere rises as much as the true count (28 -> 34 against 63 -> 71) |
| building / vegetation patches in the engine | 112 / 109 / 15 + 2 wrong (building) | 8 patches per image make few triples; in the count no gain |
| road-mask verification score | 81-114 of 158 separated (gradient 158) | the best wrong of 100 hypotheses has road IoU 0.62 (true 0.79) |
| LoveDA SegFormer-B2 (`wu-pr-gw`) | junctions found again 0.000; road IoU 0.18 | its road class is nearly absent in the drone images (0.008 of the pixels against 0.037 on the map) |

## 10. Use for LiDAR, engine changes

No file under `src/ellipse_recog/core`, `gpu` or `cpu` was changed; the LiDAR path is untouched (no identity run
needed). Changes outside the engine: `scripts/aerial/run.py` accepts run ids `ob-` and a union variant as count set
(`map_dirs(..., 'self')`); new variants in `configs/aerial/variants.toml`; new scripts `scripts/aerial/ob_*`.
For LiDAR the measured lesson carries over: line-like objects (curbs, wall lines, road edges) sampled as points slide
along the line and add to the chance side of the count as much as to the true side; they would need a line
landmark with only the perpendicular offset counted, which the engine does not have.

## 11. Cost (under load: four other agents shared the GPU and the processor)

| Step | Drone image | Map |
|---|---|---|
| road network (U-Net, 0.3 m, GPU) | 7.4 ms, 0.42 GB GPU | 0.48 s per km2 |
| LoveDA SegFormer-B5 (0.3 m, GPU) | 25 ms, 3.2 GB GPU | 3.5 s per km2 |
| SAM ViT-B automatic masks (GPU) | 6.7 s, about 4 GB GPU | 181 s per km2 |
| road centre-line points from the mask (CPU, one core) | 7.6 ms | 1.3 s per km2; 1,193 points per km2 (about 30 kB per km2 with direction) |
| land-cover junctions (CPU) | 17 ms | 5.3 s per km2 |
| patches (CPU) | 6 ms | 0.36 s per km2 |
| road-mask verification (tiles, network, FFT scores) | 43 ms per hypothesis | |

## 12. Commands

From the worktree root; `R=/home/leonard/git/ellipse-recog`, `M="scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run
python"`, `P="$R/data/work/envs/objects/.venv/bin/python -I"`, GPU jobs through `$R/scripts/tools/gpu_lock.sh shared`.

    # separate environment and weights (once)
    uv venv --python 3.11 $R/data/work/envs/objects/.venv
    uv pip install --python $R/data/work/envs/objects/.venv/bin/python torch==2.15.0 torchvision==0.29.2 \
        transformers safetensors opencv-python-headless scikit-image scipy numpy huggingface_hub segmentation_models_pytorch
    # huggingface_hub.snapshot_download into $R/data/work/envs/objects/weights/: IgorNer/segformer-b5-loveda
    #   (*.json, *.safetensors), wu-pr-gw/segformer-b2-finetuned-with-LoveDA (*.json, *.bin), Rafael990/unet-roads
    # tune frame list: data/work/demos/aerial/cache/obj/tune_frames.txt (the 204 tune frames of run.part_frames)
    bash scripts/aerial/ob_seg_all.sh                    # networks on the tune drone images and the flight-area mosaic
    bash scripts/aerial/ob_extract.sh                    # all object sets of sections 3-5
    $R/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 $P scripts/aerial/ob_sam.py      # SAM partitions
    $M scripts/aerial/ob_agree.py --seg seg_roads_030 --road 0     # section 2 (also --seg seg_loveda_030 / seg_loveda2_030)
    $M scripts/aerial/ob_study.py --dets ob_rc_roads ob_rc_lv5 ob_rj_roads ob_rj_roads_s3 ob_rj_lv5 ob_lj_lv5 \
        ob_lj_lv5_m100 ob_lj_lv2 ob_vb_lv5 ob_vb_lv5_big ob_bb_lv5 ob_sj_a0 ob_sj_a100 ob_sj_a500 harris05_d5k_ow4 \
        harris05_d5k_ow4:0.25 harris05_d5k_ow4:0.1 harris05_d5k_ow4:0.05 harris05_d5k_ow4:0.02 harris05_d5k_ow4:0.01 \
        --radius 3 5                                     # sections 3-5 (diag/ob_study.json)
    $M scripts/aerial/ob_sam_bd.py                       # SAM boundary stability (diag/ob_sam_bd.json)
    # engine (section 7); config = path under configs/aerial without .toml
    CVAR=d_harris05_d12k_ow4_z19 bash scripts/aerial/ob_runs.sh F ref_h25_cd12k ft/c64_h25_f10n10
    CVAR=u_cd12k_rc bash scripts/aerial/ob_runs.sh F cnt_cd12k_rc ft/c64_h25_f10n10
    VARIANT=d_ob_rc_roads MAPV=d_ob_rc_roads MAPDIR=ob_rc_roads bash scripts/aerial/ob_runs.sh F rc_alone ft/c64_h25_f10n10
    VARIANT=d_ob_rc_roads MAPV=d_ob_rc_roads MAPDIR=ob_rc_roads bash scripts/aerial/ob_runs.sh F rc_alone_p180 ob/c64_h25_f10n10_p180
    VARIANT=u_h5ko4_rc MAPV=u_h5ko4_rc MAPDIR=self CVAR=d_harris05_d12k_ow4_z19 bash scripts/aerial/ob_runs.sh F tri_h5k_rc_cd12k ft/c64_h25_f10n10
    CVAR=u_cd12k_bb bash scripts/aerial/ob_runs.sh F cnt_cd12k_bb ft/c64_h25_f10n10
    VARIANT=d_ob_bb_lv5 MAPV=d_ob_bb_lv5 MAPDIR=ob_bb_lv5 bash scripts/aerial/ob_runs.sh F bb_alone ft/c64_h25_f10n10
    VARIANT=u_h5ko4_bb MAPV=u_h5ko4_bb MAPDIR=self CVAR=d_harris05_d12k_ow4_z19 bash scripts/aerial/ob_runs.sh F tri_h5k_bb_cd12k ft/c64_h25_f10n10
    # road-mask verification (section 6)
    $R/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 $P scripts/aerial/ob_roadcheck.py \
        --hyp $R/data/work/demos/aerial/results/pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa.npz --N 100
    $M scripts/aerial/ob_roadcheck_eval.py --road ob-roadcheck-pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-n100.npz \
        --grad ic-scores-h1000-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa-gpu05.npz
    env -u PYTHONPATH uv run python scripts/aerial/ob_plot.py      # section 8

## 13. Not done, open decisions

- Not done: the engine on 25 km2 (no gain on the flight area; it needs the road network over the tiles of 25 km2);
  strips of 7 in the engine runs; the not-in-map control of the road-mask score and lists of 300 / 1,000; a
  dedicated road-graph network (SAM-Road, 1 m training resolution) and other road networks; SAM with other
  settings (more points, lower thresholds).
- Open: the LoveDA weights have no licence in their repository (data CC BY-NC-SA): they were used for this test only
  and must not enter a released method. The road network (CC-BY-SA-4.0) can be used with attribution.
- Open: building patches are found again almost as often as corners at a sixteenth of the chance (0.41 at 0.007).
  They did not help the engine here (8 per image; few in the report half); a use as a separate sparse layer (for
  example a building-centroid triple layer for strips) was not tried.
