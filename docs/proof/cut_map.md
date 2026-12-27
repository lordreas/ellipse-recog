# Hard out-of-map check with a map rebuilt without the place (review findings F6, F12)

Date: 2026-12-26. Measurement with the frozen final design (`ours_uf` single scan, `ours_ufa` accumulated query; two
tests S >= 3 and G >= 3, third test F >= 3.7). No change under `src/`, no threshold moved, nothing tuned. The cut is
made by the script on the map input (the list of map keyframes).

## Why

The out-of-map lines of the paper are mostly easy negatives (other city, other data set, distractor parts of joint
maps; `intervals_and_negatives.md`). The hard lines so far keep the place in the map and drop the hypotheses within
30 m of the truth after the run (`calibration.md` 2, `hard_city_route.md`). The honest form of the hardest negative:
a query from a road of the same city and the same kind as the map, with that road removed from the map and the map
statistics measured again without it.

## Choice of the data (made before any query ran)

- **NCLT, map 2012-01-15, queries: the six test sessions** (27,970 queries; car set, queries from other sessions).
  Reason: one campus driven many times, a grid of similar streets, the set with the hardest stored hard queries
  (`calibration.md` 2: 4 of 2,000). Test data: measured once, nothing chosen on it.
- **Boreas Road Trip city route, map 2020-11-26-13-58, its 33 query drives** (36,145 queries; 28,348 same direction,
  7,797 opposite). Reason: the city route holds 9 of the 10 single-scan false answers of the two-test rule, and
  `hard_city_route.md` names the rebuilt map as not done. Development area: F was chosen on data that include it.
- Both map drives have every landmark file, the accumulated map views and the repair-A odometry of every query on
  disk. MulRan was not taken: one car set and one Road Trip route were asked for, and NCLT has the harder campus.

## Terms

- **Stretch**: a contiguous part of the map route, length L along the path of the map keyframes (L = 200 m or 500 m).
- **Removed zone**: every map keyframe within R_cut (horizontal) of a keyframe of a stretch. R_cut = 50 m + the
  largest horizontal distance of any landmark from its keyframe in the extractor output of all map keyframes, rounded
  up to 10 m: NCLT 50 + 84 -> 140 m; Road Trip 50 + 100 -> 150 m. So a query on a stretch has no kept landmark within
  50 m by construction; the class below is still taken from the built map.
- **Cut map**: the map built again from the kept keyframes (`lc.OursLC.build`, the build of the deployed maps), with
  both map-only steps run again on it (single-scan views; accumulated views, window form). Thresholds come from the
  cut map only.
- **Cut query**: a query whose nearest full-map keyframe is removed and lies within 10 m (it drives a removed road).
  Every other query is a **kept-part query**.
- **d_lm**: horizontal distance from the true position to the nearest landmark of the cut map. **d_kf**: the same to
  the nearest kept map keyframe (the map drive).
- **Classes of cut queries**: **out of map**: d_lm > 50 m (every answer is a false answer). Reported apart, d_lm <=
  50 m: d_kf >= 50 m ("landmark < 50 m"); d_kf 30-50 m; 15-30 m; < 15 m (bands of finding F12). Accumulated query,
  in addition: **out of map > 110 m**: d_lm > 110 m (50 m plus the 60 m window of the joined query).
- **Found / near / wrong / refused**: answer within 2 m and 5 deg / other answer within 15 m / answer more than 15 m
  from the truth (a false answer) / no answer.
- **Hardness**: share of rows whose raw count s lies above the 99 % value of the best counts of the map views of the
  row's map (here: the cut map); 1 % if the queries were like the views (`intervals_and_negatives.md`).
- **Places**: single-linkage groups of true positions with links < 50 m (joins a road into one place); **cells**:
  distinct 50 m x 50 m cells. Interval: 95 % by places (`tail_proof.cluster_ci`); with 0 events the exact upper end.
- **Direction** (Road Trip only): same or opposite heading to the map drive at the nearest full-map keyframe.

## Method

1. Plan (`cut_map.py plan`, map poses only): stretch starts uniform on the route, seed (20261226, L); at most 5
   stretches; the zones of two stretches share no keyframe; the removed share stays at most 40 %; a draw with a gap in
   the drive is drawn again. Revisits make the zones large (the campus and the city route pass the same places
   several times), so fewer than 5 stretches fit:

| Config | Stretches (start along the route) | Map keyframes kept | Landmarks of the cut map |
|---|---|---|---|
| NCLT, 200 m | 2 (5,051 m; 175 m) | 2,178 of 3,549 (38.6 % removed) | 75,924 of 119,396 |
| NCLT, 500 m | 1 (6,674 m) | 2,262 of 3,549 (36.3 %) | 72,427 of 119,396 |
| Road Trip, 200 m | 3 (3,175 m; 7,131 m; 6,376 m) | 2,004 of 3,196 (37.3 %) | 151,470 of 249,990 |
| Road Trip, 500 m | 2 (960 m; 4,508 m) | 1,922 of 3,196 (39.9 %) | 156,719 of 249,990 |

2. Build (`cut_map.py build`): cut map from the cached landmark files; map-only step single scan (`run_views`, list of
   50, as mode `f3`) and accumulated (raw window views, as mode `f3_accrw`). The views follow the kept keyframes; a
   window does not cross a gap longer than 60 m of path.
3. Run (`cut_map.py run`): every query of the set on the cut map, single scan and accumulated (repair-A odometry:
   NCLT `nclt_xs/kf/<session>/rel_a.npz`, Road Trip `odo_fix/A/rel_<drive>.npy`). The method gets the uid, the scan
   or its landmark file and the odometry guess; the truth enters only the plan and the evaluation.
4. Decision: `map_statistics.decide_f` with the tail models of the cut map (single scan 20 views at least,
   accumulated 100).
5. The full map (`<ds>_full`) is rebuilt and run by the same code as the check.

Run time: about 2.5 GPU hours for the chain (six maps, 2 x 64,115 queries each, shared GPU), plus 0.3 h of tests.

## Check: full map rebuilt by the same code

| Set | Row | Map (landmarks, observations, keyframes) | Map-only file against the stored one | Queries: equal s and g / decision with F / label |
|---|---|---|---|---|
| NCLT | single | equal in every array | equal (`map_null/src_f3/nclt/lm_test2.npz`) | 27,970 / 27,970 / 27,970 of 27,970 |
| NCLT | accumulated | equal | equal (`src_f3_accr/nclt/lm_test2.npz`) | 27,970 / 27,970 / 27,970 of 27,970 |
| Road Trip city route | single | equal | equal (`fp_audit/obj/rt_glen_map_views.npz`) | 36,145 / 36,145 / 36,145 of 36,145 |
| Road Trip city route | accumulated | equal | equal (`final_f/rt_stats/rt_glen_map_f3_accrw.npz`) | 36,145 / 36,145 / 36,145 of 36,145 |

The stored rows: `final_f/rows/nclt_ours_uf3.parquet`, `nclt_ours_ufa3_odoA.parquet` (s, g from
`final_f/q/nclt_ours_ufa_all_odoA.jsonl`), `rt_ours_uf3.parquet`, `final_f/rt_acc/rt_glen_map__*.jsonl`. So the cut
maps differ from the deployed maps only by the removed keyframes. Beyond 200 m from the full map route the rebuilt
full map gives the stored false answers: 9 single scan, 5 accumulated (two tests), 0 with F.

Levels at eps 1e-3 (count / lead) of each map; they move by up to 4 counts with the cut:

| Map | single scan | accumulated |
|---|---|---|
| NCLT full / 200 m / 500 m | 27.0 / 16.1; 30.6 / 18.1; 24.0 / 15.4 | 47.5 / 28.7; 46.6 / 26.1; 47.9 / 31.2 |
| Road Trip full / 200 m / 500 m | 35.3 / 21.6; 34.3 / 20.4; 33.1 / 21.7 | 42.1 / 25.5; 39.6 / 26.5; 35.5 / 23.9 |

## Results

### (a) Cut queries

Entries: rows (each row is a distinct scan); places / cells; hardness; labels found / near / wrong / refused; false
answers k (places) and the upper end of the interval per 1,000. Road Trip per direction; NCLT has no direction split.

| Config | Row | Dir. | Class | Rows | Places / cells | Hardness | Two tests: f / n / w / r | False, two tests | + F: f / n / w / r | False + F |
|---|---|---|---|---|---|---|---|---|---|---|
| NCLT 200 m | single | - | **out of map** | 4,753 | 3 / 28 | 0.40 % (19) | 0 / 0 / 0 / 4,753 | **0**, [0, 0.78] | 0 / 0 / 0 / 4,753 | **0** |
| NCLT 200 m | single | - | landmark < 50 m | 1,519 | 5 / 14 | 0.66 % | 0 / 0 / 0 / 1,519 | 0 | same | 0 |
| NCLT 200 m | single | - | 30-50 m | 1,412 | 4 / 12 | 0.14 % | 0 / 0 / 0 / 1,412 | 0 | same | 0 |
| NCLT 200 m | single | - | 15-30 m | 977 | 6 / 13 | 3.07 % | 3 / 0 / 0 / 974 | 0 | 3 / 0 / 0 / 974 | 0 |
| NCLT 200 m | single | - | < 15 m | 624 | 5 / 10 | 29.2 % | 86 / 2 / 0 / 536 | 0 | 79 / 2 / 0 / 543 | 0 |
| NCLT 200 m | acc. | - | **out of map** | 4,753 | 3 / 28 | 0.82 % | 0 / 0 / 0 / 4,753 | **0**, [0, 0.78] | same | **0** |
| NCLT 200 m | acc. | - | out of map > 110 m | 2,652 | 2 / 16 | 0.79 % | 0 / 0 / 0 / 2,652 | 0 | same | 0 |
| NCLT 200 m | acc. | - | landmark < 50 m | 1,519 | 5 / 14 | 1.18 % | 0 / 0 / 0 / 1,519 | 0 | same | 0 |
| NCLT 200 m | acc. | - | 30-50 m | 1,412 | 4 / 12 | 6.30 % | 28 / 7 / 0 / 1,377 | 0 | 27 / 7 / 0 / 1,378 | 0 |
| NCLT 200 m | acc. | - | 15-30 m | 977 | 6 / 13 | 33.9 % | 198 / 38 / 0 / 741 | 0 | 193 / 38 / 0 / 746 | 0 |
| NCLT 200 m | acc. | - | < 15 m | 624 | 5 / 10 | 61.2 % | 272 / 23 / 0 / 329 | 0 | 262 / 22 / 0 / 340 | 0 |
| NCLT 500 m | single | - | **out of map** | 6,923 | 1 / 26 | 0.65 % (45) | 0 / 0 / 0 / 6,923 | **0**, [0, 0.53] | same | **0** |
| NCLT 500 m | single | - | landmark < 50 m | 817 | 5 / 13 | 0.98 % | 0 / 0 / 0 / 817 | 0 | same | 0 |
| NCLT 500 m | single | - | 30-50 m | 612 | 4 / 6 | 0.82 % | 0 / 0 / 0 / 612 | 0 | same | 0 |
| NCLT 500 m | single | - | 15-30 m | 653 | 4 / 7 | 31.7 % | 99 / 0 / 0 / 554 | 0 | 90 / 0 / 0 / 563 | 0 |
| NCLT 500 m | single | - | < 15 m | 793 | 5 / 11 | 73.6 % | 507 / 5 / 0 / 281 | 0 | 487 / 4 / 0 / 302 | 0 |
| NCLT 500 m | acc. | - | **out of map** | 6,923 | 1 / 26 | 0.53 % | 0 / 0 / 0 / 6,923 | **0**, [0, 0.53] | same | **0** |
| NCLT 500 m | acc. | - | out of map > 110 m | 3,970 | 1 / 15 | 0.28 % | 0 / 0 / 0 / 3,970 | 0 | same | 0 |
| NCLT 500 m | acc. | - | landmark < 50 m | 817 | 5 / 13 | 1.71 % | 0 / 0 / 0 / 817 | 0 | same | 0 |
| NCLT 500 m | acc. | - | 30-50 m | 612 | 4 / 6 | 16.7 % | 60 / 4 / 0 / 548 | 0 | 57 / 3 / 0 / 552 | 0 |
| NCLT 500 m | acc. | - | 15-30 m | 653 | 4 / 7 | 58.5 % | 290 / 3 / 0 / 360 | 0 | 286 / 3 / 0 / 364 | 0 |
| NCLT 500 m | acc. | - | < 15 m | 793 | 5 / 11 | 84.4 % | 568 / 43 / 0 / 182 | 0 | 559 / 38 / 0 / 196 | 0 |
| RT 200 m | single | same | **out of map** | 3,001 | 3 / 17 | 0.40 % (12) | 0 / 0 / 0 / 3,001 | **0**, [0, 1.23] | same | **0** |
| RT 200 m | single | same | landmark < 50 m | 2,717 | 6 / 21 | 2.21 % | 5 / 0 / 0 / 2,712 | 0 | same | 0 |
| RT 200 m | single | same | 30-50 m | 581 | 6 / 9 | 32.5 % | 118 / 0 / 0 / 463 | 0 | same | 0 |
| RT 200 m | single | same | 15-30 m | 432 | 6 / 17 | 62.0 % | 206 / 0 / 0 / 226 | 0 | same | 0 |
| RT 200 m | single | same | < 15 m | 393 | 6 / 9 | 86.3 % | 318 / 0 / 0 / 75 | 0 | same | 0 |
| RT 200 m | single | opposite | out of map / landmark < 50 m | 15 / 7 | 1 / 2 | 0 % | all refused | 0 / 0 | same | 0 / 0 |
| RT 200 m | acc. | same | **out of map** | 3,001 | 3 / 17 | 0.20 % | 0 / 0 / 0 / 3,001 | **0**, [0, 1.23] | same | **0** |
| RT 200 m | acc. | same | out of map > 110 m | 1,098 | 3 / 8 | 0.09 % | 0 / 0 / 0 / 1,098 | 0 | same | 0 |
| RT 200 m | acc. | same | landmark < 50 m | 2,717 | 6 / 21 | 16.8 % | 317 / 2 / 1 / 2,397 | **1** (1) | 317 / 2 / 1 / 2,397 | **1** |
| RT 200 m | acc. | same | 30-50 m | 581 | 6 / 9 | 82.3 % | 401 / 0 / 0 / 180 | 0 | same | 0 |
| RT 200 m | acc. | same | 15-30 m | 432 | 6 / 17 | 93.3 % | 368 / 0 / 0 / 64 | 0 | same | 0 |
| RT 200 m | acc. | same | < 15 m | 393 | 6 / 9 | 99.0 % | 385 / 1 / 0 / 7 | 0 | same | 0 |
| RT 200 m | acc. | opposite | out of map / landmark < 50 m | 15 / 7 | 1 / 2 | 0 % | all refused | 0 / 0 | same | 0 / 0 |
| RT 500 m | single | same | **out of map** | 5,030 | 2 / 30 | 0.28 % (14) | 0 / 0 / 0 / 5,030 | **0**, [0, 0.73] | same | **0** |
| RT 500 m | single | same | landmark < 50 m | 1,840 | 4 / 15 | 2.66 % | 16 / 0 / 0 / 1,824 | 0 | same | 0 |
| RT 500 m | single | same | 30-50 m | 392 | 5 / 8 | 24.5 % | 71 / 0 / 0 / 321 | 0 | same | 0 |
| RT 500 m | single | same | 15-30 m | 291 | 5 / 7 | 48.5 % | 108 / 0 / 0 / 183 | 0 | same | 0 |
| RT 500 m | single | same | < 15 m | 271 | 5 / 9 | 80.4 % | 204 / 0 / 0 / 67 | 0 | same | 0 |
| RT 500 m | single | opposite | landmark < 50 m | 11 | 1 / 1 | 0 % | all refused | 0 | same | 0 |
| RT 500 m | acc. | same | **out of map** | 5,030 | 2 / 30 | 0.68 % | 0 / 0 / 1 / 5,029 | **1** (1), [0, 1.11] | 0 / 0 / 0 / 5,030 | **0** |
| RT 500 m | acc. | same | out of map > 110 m | 3,740 | 2 / 22 | 0.61 % | 0 / 0 / 1 / 3,739 | 1 (the same) | 0 / 0 / 0 / 3,740 | 0 |
| RT 500 m | acc. | same | landmark < 50 m | 1,840 | 4 / 15 | 13.6 % | 209 / 0 / 1 / 1,630 | **1** (1) | 209 / 0 / 0 / 1,631 | 0 |
| RT 500 m | acc. | same | 30-50 m | 392 | 5 / 8 | 62.8 % | 231 / 0 / 0 / 161 | 0 | same | 0 |
| RT 500 m | acc. | same | 15-30 m | 291 | 5 / 7 | 85.6 % | 231 / 0 / 1 / 59 | **1** (1) | 231 / 0 / 1 / 59 | **1** |
| RT 500 m | acc. | same | < 15 m | 271 | 5 / 9 | 98.9 % | 267 / 0 / 0 / 4 | 0 | same | 0 |
| RT 500 m | acc. | opposite | landmark < 50 m | 11 | 1 / 1 | 9.1 % | all refused | 0 | same | 0 |

The 200 m and 500 m configs reuse the same query scans on other cuts; they are two measurements, not one pool. The
opposite direction of the city route has almost no cut query (22 and 11): the opposite drives use other streets.

Every false answer of a cut query (all accumulated, Road Trip, same direction):

| Config | Query | Class | d_lm / d_kf (m) | Answer to truth | Heading error | S | G | O | F | + F | Answer to the nearest removed / kept keyframe (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RT 500 m | 2025-01-08-10-59 / 1736352517079407 | out of map | 146 / 209 | 548 m | 151 deg | 3.80 | 3.51 | 0.56 | 3.32 | refused | 23 / 1.2 |
| RT 500 m | 2025-01-08-11-22 / 1736353903523743 | landmark < 50 m | 17 / 55 | 95 m | 66 deg | 3.97 | 3.73 | 0.01 | 2.98 | refused | 65 / 1.6 |
| RT 500 m | 2025-09-22-13-16 / 1758561990891296 | 15-30 m | 6 / 20 | 516 m | 105 deg | 3.13 | 3.99 | 1.94 | 3.97 | **kept** | 498 / 1.1 |
| RT 200 m | 2025-01-08-10-59 / 1736352543813782 | landmark < 50 m | 9 / 65 | 179 m | 180 deg | 3.84 | 3.79 | 3.81 | 6.38 | **kept** | 116 / 1.6 |

- All four answers lie on the kept map drive (1.1-1.6 m from a kept keyframe). Two are near the border of the removed
  zone (23 m and 65 m from it); two are far from it (116 m, reversed on the same road; 498 m).
- The kept RT 200 m answer is the reversed road kind of `hard_city_route.md` (heading 180 deg, objects agree: O
  3.81). Its query has a kept landmark 9 m away, so it is not an out-of-map query by the 50 m rule.
- No single-scan cut query is answered falsely, in any class, on either set.

Highest refused out-of-map queries (min(S, G); and the highest F refused by the three tests):

| Config | Row | Highest refused: S / G / F | Highest F refused (S / G / F) |
|---|---|---|---|
| NCLT 200 m | single | 2.71 / 3.40 / 2.09 | 2.42 / 3.29 / 2.56 |
| NCLT 200 m | acc. | 3.14 / 2.85 / 3.67 | the same |
| NCLT 500 m | single | 2.92 / 3.67 / 2.11 | 1.65 / 2.28 / 2.80 |
| NCLT 500 m | acc. | 2.59 / 2.58 / 1.89 | 2.02 / 1.32 / 2.40 |
| RT 200 m, same | single | 2.78 / 3.32 / 2.21 | 1.98 / 0.87 / 2.85 |
| RT 200 m, same | acc. | 3.06 / 2.76 / 2.34 | 1.78 / 1.63 / 3.08 |
| RT 500 m, same | single | 3.66 / 2.98 / 2.85 | 2.01 / 1.22 / 4.18 |
| RT 500 m, same | acc. | 2.85 / 3.14 / 2.32 | 1.53 / 1.17 / 4.04 |
| RT 200 m, opposite | single / acc. | 1.29 / 1.95 / 1.53; 0.53 / 0.66 / 0.18 | - |

### (b) Kept part: loss by the cut

Labels with F (found / near / wrong / refused) of the kept-part queries on the full map and on the cut map; found
lost / gained; found lost by distance of the query from the nearest removed keyframe (0-150 m / 150-300 m / more);
wrong answers with two tests on the full / cut map.

| Config | Row | Dir. | Queries | Full map, + F | Cut map, + F | Found lost / gained | Lost by distance to the cut | Wrong, two tests (full / cut) |
|---|---|---|---|---|---|---|---|---|
| NCLT 200 m | single | - | 18,685 | 13,714 / 148 / 0 / 4,823 | 12,997 / 132 / 0 / 5,556 | 871 / 154 | 731 / 140 / 0 | 0 / 0 |
| NCLT 200 m | acc. | - | 18,685 | 15,684 / 650 / 0 / 2,351 | 15,328 / 672 / 0 / 2,685 | 639 / 283 | 595 / 44 / 0 | 0 / 0 |
| NCLT 500 m | single | - | 18,172 | 12,031 / 146 / 0 / 5,995 | 12,583 / 173 / 0 / 5,416 | 224 / 776 | 190 / 34 / 0 | 0 / 0 |
| NCLT 500 m | acc. | - | 18,172 | 14,227 / 789 / 0 / 3,156 | 14,004 / 710 / 0 / 3,458 | 578 / 355 | 456 / 122 / 0 | 0 / 0 |
| RT 200 m | single | same | 21,224 | 13,556 / 2 / 0 / 7,666 | 13,619 / 3 / 0 / 7,602 | 90 / 153 | 62 / 1 / 27 | 8 / 4 |
| RT 200 m | single | opposite | 7,775 | 2,589 / 0 / 0 / 5,186 | 2,582 / 1 / 0 / 5,192 | 50 / 43 | 42 / 0 / 8 | 1 / 1 |
| RT 200 m | acc. | same | 21,224 | 14,866 / 1 / 0 / 6,357 | 14,852 / 2 / 0 / 6,370 | 35 / 21 | 31 / 0 / 4 | 5 / 2 |
| RT 200 m | acc. | opposite | 7,775 | 3,087 / 2 / 0 / 4,686 | 3,055 / 2 / 0 / 4,718 | 38 / 6 | 36 / 0 / 2 | 0 / 4 |
| RT 500 m | single | same | 20,524 | 12,777 / 3 / 0 / 7,744 | 12,932 / 8 / 0 / 7,584 | 72 / 227 | 57 / 0 / 15 | 8 / 1 |
| RT 500 m | single | opposite | 7,786 | 2,600 / 0 / 0 / 5,186 | 2,623 / 1 / 0 / 5,162 | 45 / 68 | 40 / 1 / 4 | 1 / 0 |
| RT 500 m | acc. | same | 20,524 | 14,163 / 0 / 0 / 6,361 | 14,195 / 1 / 0 / 6,328 | 5 / 37 | 1 / 2 / 2 | 5 / 1 |
| RT 500 m | acc. | opposite | 7,786 | 3,098 / 2 / 0 / 4,686 | 3,082 / 2 / 0 / 4,702 | 20 / 4 | 20 / 0 / 0 | 0 / 4 |

- With F no kept-part query is answered falsely on any cut map.
- Net change of found answers with F: NCLT 200 m -717 single (-5.2 %), -356 accumulated (-2.3 %); NCLT 500 m +552
  single (+4.6 %), -223 accumulated (-1.6 %); Road Trip -32 to +155 per row (-1.0 % to +1.2 %). Most losses lie within
  150 m of the removed zone (the views there lost their neighbours); NCLT has no query more than 300 m from a cut.
  Gains come from levels that moved down (NCLT 500 m single: count level 27.0 -> 24.0).
- New false answers with two tests on the kept part (wrong on the cut map, refused on the full map): 15, all Road
  Trip. 14 are city-route queries 200 m to 4.6 km from the full map route (the beyond-200 m line), with answers
  1.4-6.1 km away, S 3.00-4.11, G 3.00-4.77, O 0.00-0.67; 1 is an in-map query (2.2 m from the route, 76 m from the
  cut) answered 21 m off (S 3.14, G 3.18). F is 2.18-3.35 on all 15: F refuses each. On the beyond-200 m line
  (5,938 same, 4,128 opposite queries) the two tests give 8 / 1 (full map), 3 / 1 and 1 / 0 (single, 200 m / 500 m),
  2 / 4 and 1 / 4 (accumulated, 200 m / 500 m; full 5 / 0); with F 0 on every map.

## How the rate compares with the easy lines

Out-of-map cut queries, single scan (rows; false with two tests / with F):

| Line | Rows | Hardness | Two tests | + F |
|---|---|---|---|---|
| NCLT cut, 200 m / 500 m | 4,753 / 6,923 | 0.40 % / 0.65 % | 0 / 0 | 0 / 0 |
| Road Trip city route cut, same, 200 m / 500 m | 3,001 / 5,030 | 0.40 % / 0.28 % | 0 / 0 | 0 / 0 |
| Car control, six sets (stored) | 16,758 | 0.02 % | 0 | 0 |
| Joint maps, test (stored) | 15,000 | 0.17 % | 0 | 0 |
| Car outside the map, six sets (stored) | 26,916 | 0.65 % | 1 | 1 |
| Road Trip city route > 200 m (stored) | 10,066 | 0.91 % | 9 | 0 |
| Hard car queries, place taken out after the run (stored) | 12,000 | 1.47 % | 6 | 5 |

Accumulated: 0 of 4,753, 0 of 6,923 (NCLT), 0 of 3,001 and 1 of 5,030 (Road Trip same direction; F removes it).

- By hardness the out-of-map cut queries are not hard: 0.28-0.65 % single scan, 0.20-0.82 % accumulated, at or below the 1 % of the views, the level of
  the stored car-outside line and below the city route beyond 200 m and the hard car queries. Taking the road out of
  the map and measuring the statistics again leaves no part of the map that scores like the removed road.
- The false-answer count is 0 in 19,707 single-scan out-of-map rows (two tests and F) and 1 in 19,707 accumulated
  rows (two tests; 0 with F). The upper ends by rows are 0.53-1.23 per 1,000 per config: these rows bound the rate
  no better than the easy lines; the rows come from 1-3 linked places per config.
- Where the cut queries are hard is near the kept map: in the 15-30 m and 30-50 m bands the hardness is 0.14-93 % (the
  kept map still covers the place) and answers are mostly found answers. The false answers that do appear lie there
  (and at d_lm < 50 m with d_kf >= 50 m): 3 false answers with two tests in the 6,253 accumulated city-route rows of
  the classes landmark < 50 m, 30-50 m and 15-30 m; F removes 1 and keeps 2. Single scan: 0 in these classes on both
  sets.

## Limits

- One NCLT map and one Road Trip route; the cuts remove 36-40 % of each map, so the cut maps are smaller than the
  deployed maps (1,922-2,262 views). 1-3 stretches per config fit, not 5 (revisits make the zones large).
- Out-of-map rows of one config share a few roads (1-3 linked places): a measured 0 is a weak bound on a rate.
- The city route is development data (F chosen on it); NCLT sessions are test data, measured once here.
- The removal radius uses the largest landmark range; a smaller radius (more queries in the 15-50 m bands, closer to
  the kept map) was not run.
- Statistics of the cut maps use their own views; the earlier construction (place dropped after the run, statistics
  of the full map) stays the harder test for poses just past a hole (`calibration.md` 2).
- No MulRan or other Road Trip route; no dense check of the four false answers.

## Files

- `scripts/proof/cut_map.py` (plan, build, run, clean, table), `scripts/proof/cut_map_chain.sh` (chain: shared GPU
  jobs, one process; end marker `END cut_map_chain`).
- Plan and queries: `data/work/demos/proof/cut_map/plan.json`, `queries_{nclt,glen}.pkl`; table:
  `data/work/demos/proof/cut_map/table.json`.
- Rows, map-only files, kept landmarks, logs: `/media/leonard/T9/ellipse-recog/cut_map/{rows,stats,geom,logs}`; the
  map folders and engine caches were deleted after each config.
